//! TF_Q35_DFLASH_TRACE=<file>: one exact, versioned JSON line per verified
//! DFlash proposal.
//!
//! Port of `zig/src/families/qwen3_5/cuda_draft_trace.zig` (265 lines) and its
//! seven walks in `cuda_draft_trace_test.zig` (335 lines, tests at `:10`, `:91`,
//! `:129`, `:174`, `:211`, `:266`, `:322`).
//!
//! Host adaptations: Rust has no allocating writer/parsed arena, so
//! `parse` returns an owned [`Record`] built with `serde_json::Value`,
//! `write_record` writes into any `std::io::Write`, `Snapshot::save` copies
//! into owned `Vec`/arrays and its `deinit` needs no allocator, `Trace` owns a
//! `std::fs::File` and its `open_path`/`from_env` take no allocator or `Io`,
//! and `drop` simply takes the boxed trace (the file closes on drop). The
//! producer call sites in `cuda_draft.zig`/`cuda_draft_frame.zig`/
//! `cuda_draft_support.zig` remain unported; their scratch `steps`/`captures`
//! fields are not stored in safe `Trace` because upstream points `GrowTrace`
//! slices into the `steps` allocation (self-referential in Rust).

use std::io::{self, Write};

use serde_json::{Map, Value};
use tensorfold_lanes::Sampling as LanesSampling;
use tensorfold_lanes::draft_tree::{self, Candidates, GrowNode, GrowTrace, Layout};

/// The logprob row's words (`LP_WORDS` is private in `draft_tree`; recomputed
/// from its public `LP_TOP`).
///
/// Upstream: `cuda_draft_trace.zig:10  pub const lp_words`.
pub const LP_WORDS: usize = 3 + 2 * draft_tree::LP_TOP;
/// Where a row's candidate ids start.
///
/// Upstream: `cuda_draft_trace.zig:11  pub const ids_offset`.
pub const IDS_OFFSET: usize = 2 * 4;
/// Where a row's unary logits start.
///
/// Upstream: `cuda_draft_trace.zig:12  pub const unary_offset`.
pub const UNARY_OFFSET: usize = (2 + draft_tree::LP_TOP) * 4;

/// The wire/validation/IO refusal set (upstream's inferred error sets).
#[derive(Debug)]
pub enum Error {
    BadDraftTrace,
    UnsupportedTraceVersion,
    Json(serde_json::Error),
    Schema(String),
    Io(io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadDraftTrace => f.write_str("BadDraftTrace"),
            Error::UnsupportedTraceVersion => f.write_str("UnsupportedTraceVersion"),
            Error::Json(e) => write!(f, "{e}"),
            Error::Schema(why) => f.write_str(why),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Json(e) => Some(e),
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

/// Borrowed host values: proposal capture precedes selection-base reuse;
/// accepted rows arrive at absorption.
///
/// Upstream: `cuda_draft_trace.zig:15  pub const Round`.
#[derive(Clone)]
pub struct Round<'a> {
    pub stream: &'a str,
    pub position: u64,
    pub pending: u32,
    pub offered: usize,
    pub nodes: &'a [u32],
    pub parents: &'a [i32],
    pub own: &'a [f64],
    pub accepted_rows: &'a [u32],
    pub accepted_tokens: &'a [u32],
    pub frontier: &'a [GrowNode],
    pub frontier_expected: usize,
    pub frontier_complete: bool,
    pub candidates: Candidates<'a>,
    pub sampling: Option<LanesSampling>,
}

impl Default for Round<'_> {
    fn default() -> Self {
        Round {
            stream: "",
            position: 0,
            pending: 0,
            offered: 0,
            nodes: &[],
            parents: &[],
            own: &[],
            accepted_rows: &[],
            accepted_tokens: &[],
            frontier: &[],
            frontier_expected: 0,
            frontier_complete: true,
            candidates: Candidates::default(),
            sampling: None,
        }
    }
}

/// Dummy node for the untouched tail of a snapshot's fixed frontier array
/// (upstream leaves it undefined).
const EMPTY_NODE: GrowNode = GrowNode {
    sequence: 0,
    cost: 0.0,
    parent: 0,
    token: 0,
    row: 0,
    own: 0.0,
};

/// Owned replay inputs: another hold can reuse shared staging before this
/// round's absorb.
///
/// Upstream: `cuda_draft_trace.zig:32  pub fn Snapshot`.
pub struct Snapshot<const FRONTIER_CAPACITY: usize> {
    words: Vec<u8>,
    nodes: [GrowNode; FRONTIER_CAPACITY],
    frontier_len: usize,
    frontier_expected: usize,
    frontier_complete: bool,
    topk: usize,
    rank: usize,
    layout: Layout,
    position: u64,
    pending: u32,
    sampling: Option<LanesSampling>,
}

impl<const FRONTIER_CAPACITY: usize> Default for Snapshot<FRONTIER_CAPACITY> {
    fn default() -> Self {
        Snapshot {
            words: Vec::new(),
            nodes: [EMPTY_NODE; FRONTIER_CAPACITY],
            frontier_len: 0,
            frontier_expected: 0,
            frontier_complete: true,
            topk: 0,
            rank: 0,
            layout: Layout::default(),
            position: 0,
            pending: 0,
            sampling: None,
        }
    }
}

impl<const FRONTIER_CAPACITY: usize> Snapshot<FRONTIER_CAPACITY> {
    /// Saves a hold's raw words and captured frontier into owned storage.
    ///
    /// Upstream: `cuda_draft_trace.zig:44  pub fn save`.
    ///
    /// # Errors
    /// [`Error::BadDraftTrace`] for table/apart candidates or an oversized
    /// capture.
    pub fn save(
        &mut self,
        source: Candidates<'_>,
        capture: &GrowTrace<'_>,
        position: u64,
        pending: u32,
        sampling: Option<LanesSampling>,
    ) -> Result<(), Error> {
        if source.table
            || source.apart.is_some()
            || capture.len > FRONTIER_CAPACITY
            || capture.len > capture.nodes.len()
        {
            return Err(Error::BadDraftTrace);
        }
        self.words.clear();
        self.words.extend_from_slice(source.words);
        self.nodes[..capture.len].copy_from_slice(&capture.nodes[..capture.len]);
        self.frontier_len = capture.len;
        self.frontier_expected = capture.expected;
        self.frontier_complete = !capture.overflow;
        self.topk = source.topk;
        self.rank = source.rank;
        self.layout = source.layout;
        self.position = position;
        self.pending = pending;
        self.sampling = sampling;
        Ok(())
    }

    /// The snapshot's candidates over the caller's codebooks.
    ///
    /// Upstream: `cuda_draft_trace.zig:62  pub fn candidates`.
    #[must_use]
    pub fn candidates<'a>(
        &'a self,
        predecessor: &'a [u16],
        successor: &'a [u16],
    ) -> Candidates<'a> {
        Candidates {
            words: &self.words,
            topk: self.topk,
            rank: self.rank,
            predecessor,
            successor,
            layout: self.layout,
            ..Candidates::default()
        }
    }

    /// The captured frontier.
    ///
    /// Upstream: `cuda_draft_trace.zig:66  pub fn frontier`.
    #[must_use]
    pub fn frontier(&self) -> &[GrowNode] {
        &self.nodes[..self.frontier_len]
    }

    /// Releases the snapshot's owned words and resets it.
    ///
    /// Upstream: `cuda_draft_trace.zig:70  pub fn deinit` (Rust's owned `Vec`
    /// frees itself; no allocator argument is needed).
    pub fn deinit(&mut self) {
        *self = Self::default();
    }
}

/// Bit-preserving wire form; `own` and sampling temperature are `f64` bits and
/// `unary` is `f32` bits.
///
/// Upstream: `cuda_draft_trace.zig:78  pub const Row`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub ids: Vec<u32>,
    pub unary: Vec<u32>,
}

/// Wire sampling replay inputs.
///
/// Upstream: `cuda_draft_trace.zig:79  pub const Sampling`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: u64,
}

/// Wire growth parameters (exact `f64` bits).
///
/// Upstream: `cuda_draft_trace.zig:80  pub const Parameters`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Parameters {
    pub scale: u64,
    pub edge: u64,
    pub noise: u64,
}

/// One wire frontier node.
///
/// Upstream: `cuda_draft_trace.zig:81  pub const Frontier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frontier {
    pub sequence: u32,
    pub parent: i32,
    pub token: u32,
    pub row: u32,
    pub own: u64,
    pub cost: u64,
}

/// The parsed wire record (owned Rust slices/strings; upstream returns
/// `std.json.Parsed(Record)`).
///
/// Upstream: `cuda_draft_trace.zig:82  pub const Record`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub v: u8,
    pub stream: String,
    pub position: u64,
    pub pending: u32,
    pub offered: u32,
    pub rank: u32,
    pub topk: u32,
    pub sampling: Option<Sampling>,
    pub parameters: Parameters,
    pub nodes: Vec<u32>,
    pub parents: Vec<i32>,
    pub own: Vec<u64>,
    pub candidates: Vec<Row>,
    pub frontier_count: Option<u32>,
    pub frontier_expected: Option<u32>,
    pub frontier: Vec<Frontier>,
    pub accepted_rows: Vec<u32>,
    pub accepted_tokens: Vec<u32>,
    pub accepted_nodes: Vec<i32>,
}

fn empty_slice() -> &'static [Value] {
    &[]
}

fn as_object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, Error> {
    value
        .as_object()
        .ok_or_else(|| Error::Schema(format!("{what}: expected an object")))
}

fn as_u64(value: &Value, what: &str) -> Result<u64, Error> {
    value
        .as_u64()
        .ok_or_else(|| Error::Schema(format!("{what}: expected an unsigned integer")))
}

fn as_i64(value: &Value, what: &str) -> Result<i64, Error> {
    value
        .as_i64()
        .ok_or_else(|| Error::Schema(format!("{what}: expected a signed integer")))
}

fn as_u32(value: &Value, what: &str) -> Result<u32, Error> {
    let n = as_u64(value, what)?;
    u32::try_from(n).map_err(|_| Error::Schema(format!("{what}: out of u32 range")))
}

fn as_i32(value: &Value, what: &str) -> Result<i32, Error> {
    let n = as_i64(value, what)?;
    i32::try_from(n).map_err(|_| Error::Schema(format!("{what}: out of i32 range")))
}

fn field_u64(obj: &Map<String, Value>, key: &str, default: u64) -> Result<u64, Error> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => as_u64(v, key),
    }
}

fn field_u32(obj: &Map<String, Value>, key: &str, default: u32) -> Result<u32, Error> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => as_u32(v, key),
    }
}

fn field_array<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a [Value], Error> {
    match obj.get(key) {
        None => Ok(empty_slice()),
        Some(Value::Array(a)) => Ok(a.as_slice()),
        Some(_) => Err(Error::Schema(format!("{key}: expected an array"))),
    }
}

fn vec_u32(obj: &Map<String, Value>, key: &str) -> Result<Vec<u32>, Error> {
    field_array(obj, key)?
        .iter()
        .map(|v| as_u32(v, key))
        .collect()
}

fn vec_i32(obj: &Map<String, Value>, key: &str) -> Result<Vec<i32>, Error> {
    field_array(obj, key)?
        .iter()
        .map(|v| as_i32(v, key))
        .collect()
}

fn vec_u64(obj: &Map<String, Value>, key: &str) -> Result<Vec<u64>, Error> {
    field_array(obj, key)?
        .iter()
        .map(|v| as_u64(v, key))
        .collect()
}

fn parse_row(value: &Value) -> Result<Row, Error> {
    let obj = as_object(value, "candidate")?;
    Ok(Row {
        ids: vec_u32(obj, "ids")?,
        unary: vec_u32(obj, "unary")?,
    })
}

fn parse_sampling(obj: &Map<String, Value>) -> Result<Sampling, Error> {
    let seed = obj
        .get("seed")
        .ok_or_else(|| Error::Schema("sampling.seed: missing field".to_string()))?;
    let temperature = obj
        .get("temperature")
        .ok_or_else(|| Error::Schema("sampling.temperature: missing field".to_string()))?;
    Ok(Sampling {
        seed: as_u64(seed, "sampling.seed")?,
        temperature: as_u64(temperature, "sampling.temperature")?,
    })
}

fn parse_parameters(value: &Value) -> Result<Parameters, Error> {
    let obj = as_object(value, "parameters")?;
    Ok(Parameters {
        scale: field_u64(obj, "scale", 0)?,
        edge: field_u64(obj, "edge", 0)?,
        noise: field_u64(obj, "noise", 0)?,
    })
}

fn parse_frontier(value: &Value) -> Result<Frontier, Error> {
    let obj = as_object(value, "frontier node")?;
    let required = |key: &str| {
        obj.get(key)
            .ok_or_else(|| Error::Schema(format!("frontier.{key}: missing field")))
    };
    Ok(Frontier {
        sequence: as_u32(required("sequence")?, "frontier.sequence")?,
        parent: as_i32(required("parent")?, "frontier.parent")?,
        token: as_u32(required("token")?, "frontier.token")?,
        row: as_u32(required("row")?, "frontier.row")?,
        own: as_u64(required("own")?, "frontier.own")?,
        cost: as_u64(required("cost")?, "frontier.cost")?,
    })
}

fn parse_optional_u32(obj: &Map<String, Value>, key: &str) -> Result<Option<u32>, Error> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(as_u32(v, key)?)),
    }
}

/// Parses one wire line and refuses a version other than 2.
///
/// Upstream: `cuda_draft_trace.zig:104  pub fn parse`.
///
/// # Errors
/// [`Error::Json`]/[`Error::Schema`] for malformed input, or
/// [`Error::UnsupportedTraceVersion`] when `v != 2`.
pub fn parse(text: &str) -> Result<Record, Error> {
    let value: Value = serde_json::from_str(text).map_err(Error::Json)?;
    let obj = as_object(&value, "record")?;
    let v_value = obj
        .get("v")
        .ok_or_else(|| Error::Schema("v: missing field".to_string()))?;
    let v_u64 = as_u64(v_value, "v")?;
    let v = u8::try_from(v_u64).map_err(|_| Error::Schema("v: out of u8 range".to_string()))?;
    let stream = match obj.get("stream") {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(Error::Schema("stream: expected a string".to_string())),
    };
    let sampling = match obj.get("sampling") {
        None | Some(Value::Null) => None,
        Some(Value::Object(s)) => Some(parse_sampling(s)?),
        Some(_) => return Err(Error::Schema("sampling: expected an object".to_string())),
    };
    let parameters = match obj.get("parameters") {
        None | Some(Value::Null) => Parameters::default(),
        Some(p) => parse_parameters(p)?,
    };
    let candidates = field_array(obj, "candidates")?
        .iter()
        .map(parse_row)
        .collect::<Result<Vec<_>, _>>()?;
    let frontier = field_array(obj, "frontier")?
        .iter()
        .map(parse_frontier)
        .collect::<Result<Vec<_>, _>>()?;
    let record = Record {
        v,
        stream,
        position: field_u64(obj, "position", 0)?,
        pending: field_u32(obj, "pending", 0)?,
        offered: field_u32(obj, "offered", 0)?,
        rank: field_u32(obj, "rank", 0)?,
        topk: field_u32(obj, "topk", 0)?,
        sampling,
        parameters,
        nodes: vec_u32(obj, "nodes")?,
        parents: vec_i32(obj, "parents")?,
        own: vec_u64(obj, "own")?,
        candidates,
        frontier_count: parse_optional_u32(obj, "frontier_count")?,
        frontier_expected: parse_optional_u32(obj, "frontier_expected")?,
        frontier,
        accepted_rows: vec_u32(obj, "accepted_rows")?,
        accepted_tokens: vec_u32(obj, "accepted_tokens")?,
        accepted_nodes: vec_i32(obj, "accepted_nodes")?,
    };
    if record.v != 2 {
        return Err(Error::UnsupportedTraceVersion);
    }
    Ok(record)
}

fn write_array<W: Write, T: std::fmt::Display>(w: &mut W, values: &[T]) -> Result<(), Error> {
    w.write_all(b"[")?;
    for (i, value) in values.iter().enumerate() {
        if i != 0 {
            w.write_all(b",")?;
        }
        write!(w, "{value}")?;
    }
    w.write_all(b"]")?;
    Ok(())
}

fn write_own_array<W: Write>(w: &mut W, values: &[f64]) -> Result<(), Error> {
    w.write_all(b"[")?;
    for (i, value) in values.iter().enumerate() {
        if i != 0 {
            w.write_all(b",")?;
        }
        write!(w, "{}", value.to_bits())?;
    }
    w.write_all(b"]")?;
    Ok(())
}

fn read_word(row: &[u8], word: usize) -> u32 {
    let at = word * 4;
    u32::from_ne_bytes(row[at..at + 4].try_into().expect("four bytes"))
}

fn validate(r: &Round<'_>) -> Result<(), Error> {
    if r.offered > r.nodes.len()
        || r.parents.len() != r.nodes.len()
        || r.own.len() != r.nodes.len()
        || !r.frontier_complete
        || r.frontier_expected != r.frontier.len()
        || r.candidates.table
        || r.candidates.apart.is_some()
        || r.candidates.topk > draft_tree::LP_TOP
        || r.accepted_rows.len() != r.accepted_tokens.len()
    {
        return Err(Error::BadDraftTrace);
    }
    for (i, node) in r.frontier.iter().enumerate() {
        if node.sequence != i as u32 || !node.own.is_finite() || !node.cost.is_finite() {
            return Err(Error::BadDraftTrace);
        }
    }
    let layout = r.candidates.layout;
    let row_bytes = layout.words * 4;
    if row_bytes == 0
        || row_bytes < UNARY_OFFSET + r.candidates.topk * 4
        || r.candidates.words.len() % row_bytes != 0
        || layout.ids + r.candidates.topk > layout.words
        || layout.logits + r.candidates.topk > layout.words
    {
        return Err(Error::BadDraftTrace);
    }
    let projected_len = (r.candidates.words.len() / row_bytes) * r.candidates.rank * 2;
    if !r.candidates.projected.is_empty() && r.candidates.projected.len() != projected_len {
        return Err(Error::BadDraftTrace);
    }
    Ok(())
}

/// One complete line, built before any file write so an invalid or failed
/// record is never half a line.
///
/// Upstream: `cuda_draft_trace.zig:132  pub fn writeRecord`.
///
/// # Errors
/// [`Error::BadDraftTrace`] for an inconsistent round, or the writer's error.
pub fn write_record<W: Write>(w: &mut W, r: &Round<'_>) -> Result<(), Error> {
    validate(r)?;
    w.write_all(b"{\"v\":2,\"stream\":")?;
    let stream = serde_json::to_string(r.stream).map_err(Error::Json)?;
    w.write_all(stream.as_bytes())?;
    write!(
        w,
        ",\"position\":{},\"pending\":{},\"offered\":{},\"rank\":{},\"topk\":{}",
        r.position, r.pending, r.offered, r.candidates.rank, r.candidates.topk
    )?;
    if let Some(s) = r.sampling {
        write!(
            w,
            ",\"sampling\":{{\"seed\":{},\"temperature\":{}}}",
            s.seed,
            s.temperature.to_bits()
        )?;
    }
    write!(
        w,
        ",\"parameters\":{{\"scale\":{},\"edge\":{},\"noise\":{}}}",
        draft_tree::SCALE.to_bits(),
        draft_tree::EDGE_WEIGHT.to_bits(),
        draft_tree::NOISE_WEIGHT.to_bits()
    )?;
    w.write_all(b",\"nodes\":")?;
    write_array(w, r.nodes)?;
    w.write_all(b",\"parents\":")?;
    write_array(w, r.parents)?;
    w.write_all(b",\"own\":")?;
    write_own_array(w, r.own)?;
    w.write_all(b",\"candidates\":[")?;
    let layout = r.candidates.layout;
    let row_bytes = layout.words * 4;
    let rows = r.candidates.words.len() / row_bytes;
    for i in 0..rows {
        if i != 0 {
            w.write_all(b",")?;
        }
        let row = &r.candidates.words[i * row_bytes..(i + 1) * row_bytes];
        let ids: Vec<u32> = (0..r.candidates.topk)
            .map(|k| read_word(row, layout.ids + k))
            .collect();
        let unary: Vec<u32> = (0..r.candidates.topk)
            .map(|k| read_word(row, layout.logits + k))
            .collect();
        w.write_all(b"{\"ids\":")?;
        write_array(w, &ids)?;
        w.write_all(b",\"unary\":")?;
        write_array(w, &unary)?;
        w.write_all(b"}")?;
    }
    w.write_all(b"],\"frontier_count\":")?;
    write!(w, "{}", r.frontier.len())?;
    write!(w, ",\"frontier_expected\":{}", r.frontier_expected)?;
    w.write_all(b",\"frontier\":[")?;
    for (i, node) in r.frontier.iter().enumerate() {
        if i != 0 {
            w.write_all(b",")?;
        }
        write!(
            w,
            "{{\"sequence\":{},\"parent\":{},\"token\":{},\"row\":{},\"own\":{},\"cost\":{}}}",
            node.sequence,
            node.parent,
            node.token,
            node.row,
            node.own.to_bits(),
            node.cost.to_bits()
        )?;
    }
    w.write_all(b"],\"accepted_rows\":")?;
    write_array(w, r.accepted_rows)?;
    w.write_all(b",\"accepted_tokens\":")?;
    write_array(w, r.accepted_tokens)?;
    w.write_all(b",\"accepted_nodes\":[")?;
    for (i, &row) in r.accepted_rows.iter().enumerate() {
        if i != 0 {
            w.write_all(b",")?;
        }
        let node: i32 = if row > 0 && row as usize <= r.offered && row as usize <= r.nodes.len() {
            (row - 1) as i32
        } else {
            -1
        };
        write!(w, "{node}")?;
    }
    w.write_all(b"]}\n")?;
    Ok(())
}

/// Closes and forgets a trace slot.
///
/// Upstream: `cuda_draft_trace.zig:203  pub fn drop`.
pub fn drop(slot: &mut Option<Box<Trace>>) {
    let _ = slot.take();
}

/// An open `TF_Q35_DFLASH_TRACE` file and its stopped/faulted state.
///
/// Upstream: `cuda_draft_trace.zig:213  pub const Trace`.
pub struct Trace {
    file: std::fs::File,
    pub broken: bool,
    pub dropped: u64,
}

impl Trace {
    /// Counts one dropped snapshot and stops the trace.
    ///
    /// Upstream: `cuda_draft_trace.zig:224  pub fn recordDrop`.
    pub fn record_drop(&mut self) {
        self.dropped += 1;
        self.broken = true;
        eprintln!(
            "TF_Q35_DFLASH_TRACE: snapshot allocation failed; one record dropped and the trace stops here"
        );
    }

    /// Opens the trace named by `TF_Q35_DFLASH_TRACE`, or none when unset,
    /// blank, invalid or unopenable.
    ///
    /// Upstream: `cuda_draft_trace.zig:229  pub fn fromEnv`.
    #[must_use]
    pub fn from_env() -> Option<Box<Trace>> {
        const NAME: &str = "TF_Q35_DFLASH_TRACE";
        let raw = tensorfold_core::environment_read::raw_text(NAME);
        let path = match tensorfold_core::environment_read::path(NAME, raw.as_deref()) {
            Ok(path) => path,
            Err(_) => {
                eprintln!("TF_Q35_DFLASH_TRACE: invalid path; no trace");
                return None;
            }
        };
        match open_path(path) {
            Ok(trace) => trace,
            Err(e) => {
                eprintln!("TF_Q35_DFLASH_TRACE: cannot open the file ({e}); no trace");
                None
            }
        }
    }

    /// Writes one complete record line, stopping the trace on a refusal or a
    /// short/failed write.
    ///
    /// Upstream: `cuda_draft_trace.zig:241  pub fn line`.
    pub fn line(&mut self, r: &Round<'_>) {
        if self.broken {
            return;
        }
        let mut text = Vec::new();
        if let Err(e) = write_record(&mut text, r) {
            self.broken = true;
            eprintln!("TF_Q35_DFLASH_TRACE: invalid round ({e}); the trace stops here");
            return;
        }
        let n = self.file.write(&text).unwrap_or(0);
        if n == text.len() {
            return;
        }
        self.broken = true;
        eprintln!(
            "TF_Q35_DFLASH_TRACE: a write gave {n} of {} bytes; the trace stops here",
            text.len()
        );
    }
}

/// Opens `path` (none or blank: no trace), creating/truncating the file.
///
/// Upstream: `cuda_draft_trace.zig:258  pub fn openPath`.
///
/// # Errors
/// The file-create refusal.
pub fn open_path(path: Option<&str>) -> Result<Option<Box<Trace>>, Error> {
    let Some(path) = path else {
        return Ok(None);
    };
    if path.is_empty() {
        return Ok(None);
    }
    let file = std::fs::File::create(path)?;
    Ok(Some(Box::new(Trace {
        file,
        broken: false,
        dropped: 0,
    })))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn bits(x: f64) -> u64 {
        x.to_bits()
    }

    fn bytes_u32(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn bytes_u16(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn line(r: &Round<'_>) -> Vec<u8> {
        let mut text = Vec::new();
        write_record(&mut text, r).expect("write record");
        text
    }

    fn parsed(r: &Round<'_>) -> Record {
        let text = line(r);
        let body = std::str::from_utf8(&text).expect("utf8");
        parse(body.trim_end_matches('\n')).expect("parse record")
    }

    /// Mirrors `cuda_draft_trace_test.zig:10`: local scores, ordered frontier
    /// and accepted path round-trip exactly.
    #[test]
    fn local_scores_ordered_frontier_and_accepted_path_round_trip_exactly() {
        let words: [u32; LP_WORDS * 2] = std::array::from_fn(|i| (1000 + i * 17) as u32);
        let hp: [u16; 8] = [
            0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc0, 0x0001,
        ];
        let nodes = [41u32, 42, 43];
        let parents = [-1i32, 0, 0];
        let own = [-0.0f64, -0.25, -0.5];
        let frontier = [
            GrowNode {
                sequence: 0,
                parent: -1,
                token: 41,
                row: 0,
                own: -0.0,
                cost: 0.0,
            },
            GrowNode {
                sequence: 1,
                parent: -1,
                token: 40,
                row: 0,
                own: -2.0,
                cost: 2.0,
            },
            GrowNode {
                sequence: 2,
                parent: 0,
                token: 42,
                row: 1,
                own: -0.25,
                cost: 0.25,
            },
            GrowNode {
                sequence: 3,
                parent: 0,
                token: 43,
                row: 1,
                own: -0.5,
                cost: 0.5,
            },
        ];
        let accepted_rows = [1u32, 2, 5];
        let accepted_tokens = [41u32, 42, 99];
        let words_bytes = bytes_u32(&words);
        let hp_bytes = bytes_u16(&hp);
        let candidates = Candidates {
            words: &words_bytes,
            projected: &hp_bytes,
            topk: 3,
            predecessor: &[],
            successor: &[],
            rank: 4,
            ..Candidates::default()
        };
        let r = parsed(&Round {
            stream: "request\\\"one",
            position: 123,
            pending: 40,
            offered: 3,
            nodes: &nodes,
            parents: &parents,
            own: &own,
            accepted_rows: &accepted_rows,
            accepted_tokens: &accepted_tokens,
            candidates,
            frontier: &frontier,
            frontier_expected: frontier.len(),
            ..Round::default()
        });
        assert_eq!(2, r.v);
        assert_eq!("request\\\"one", r.stream);
        assert_eq!(123, r.position);
        assert_eq!(40, r.pending);
        assert_eq!(3, r.offered);
        assert_eq!(4, r.rank);
        assert_eq!(3, r.topk);
        assert_eq!(nodes, r.nodes.as_slice());
        assert_eq!(parents, r.parents.as_slice());
        for (want, actual) in own.iter().zip(&r.own) {
            assert_eq!(bits(*want), *actual);
        }
        assert_eq!(bits(draft_tree::SCALE), r.parameters.scale);
        assert_eq!(bits(draft_tree::EDGE_WEIGHT), r.parameters.edge);
        assert_eq!(bits(draft_tree::NOISE_WEIGHT), r.parameters.noise);
        assert_eq!(frontier.len(), r.frontier.len());
        assert_eq!(
            frontier.len() as u32,
            r.frontier_expected.expect("expected")
        );
        assert_eq!(frontier.len() as u32, r.frontier_count.expect("count"));
        for (want, actual) in frontier.iter().zip(&r.frontier) {
            assert_eq!(want.sequence, actual.sequence);
            assert_eq!(want.parent, actual.parent);
            assert_eq!(want.token, actual.token);
            assert_eq!(want.row as u32, actual.row);
            assert_eq!(bits(want.own), actual.own);
            assert_eq!(bits(want.cost), actual.cost);
        }
        assert_eq!(accepted_rows, r.accepted_rows.as_slice());
        assert_eq!(accepted_tokens, r.accepted_tokens.as_slice());
        assert_eq!([0, 1, -1], r.accepted_nodes.as_slice());
        assert_eq!(2, r.candidates.len());
        for (i, row) in r.candidates.iter().enumerate() {
            let word_slice = &words[i * LP_WORDS..][..LP_WORDS];
            let row_bytes = bytes_u32(word_slice);
            let ids = row_bytes[IDS_OFFSET..IDS_OFFSET + 3 * 4]
                .chunks_exact(4)
                .map(|b| u32::from_ne_bytes(b.try_into().expect("word")))
                .collect::<Vec<_>>();
            let unary = row_bytes[UNARY_OFFSET..UNARY_OFFSET + 3 * 4]
                .chunks_exact(4)
                .map(|b| u32::from_ne_bytes(b.try_into().expect("word")))
                .collect::<Vec<_>>();
            assert_eq!(ids, row.ids);
            assert_eq!(unary, row.unary);
        }
        assert!(matches!(
            parse("{\"v\":1}"),
            Err(Error::UnsupportedTraceVersion)
        ));
    }

    /// Mirrors `cuda_draft_trace_test.zig:91`: sampled replay preserves its
    /// seed and exact temperature.
    #[test]
    fn sampled_replay_preserves_its_seed_and_exact_temperature() {
        let words = vec![0u32; LP_WORDS];
        let hp: [u16; 4] = [0x3f80, 0xbf80, 0x0000, 0x8000];
        let sampling = LanesSampling {
            seed: 0xfedc_ba98_7654_3210,
            temperature: 0.75,
            ..LanesSampling::default()
        };
        let words_bytes = bytes_u32(&words);
        let hp_bytes = bytes_u16(&hp);
        let candidates = Candidates {
            words: &words_bytes,
            projected: &hp_bytes,
            topk: 3,
            rank: 4,
            predecessor: &[],
            successor: &[],
            ..Candidates::default()
        };
        let r = parsed(&Round {
            stream: "sampled",
            position: 77,
            pending: 9,
            offered: 0,
            nodes: &[],
            parents: &[],
            own: &[],
            accepted_rows: &[],
            accepted_tokens: &[],
            candidates,
            sampling: Some(sampling),
            ..Round::default()
        });
        let saved = r.sampling.expect("sampled replay");
        assert_eq!(sampling.seed, saved.seed);
        assert_eq!(bits(sampling.temperature), saved.temperature);
        let replay = LanesSampling {
            seed: saved.seed,
            temperature: f64::from_bits(saved.temperature),
            ..LanesSampling::default()
        };
        assert_eq!(sampling.seed, replay.seed);
        assert_eq!(bits(sampling.temperature), bits(replay.temperature));
    }

    /// Mirrors `cuda_draft_trace_test.zig:129`: all fifteen rows preserve
    /// candidate scores without raw projections.
    #[test]
    fn all_fifteen_rows_preserve_candidate_scores_without_raw_projections() {
        let mut words = vec![0u32; 15 * LP_WORDS];
        for (i, x) in words.iter_mut().enumerate() {
            *x = (i as f32).to_bits();
        }
        for row in 0..15 {
            for j in 0..16 {
                words[row * LP_WORDS + 2 + j] = (row * 16 + j) as u32;
                words[row * LP_WORDS + 2 + draft_tree::LP_TOP + j] =
                    ((row * 16 + j) as f32).to_bits();
            }
        }
        let hp: Vec<u16> = (0..15 * 256).map(|i| (i * 65521) as u16).collect();
        let words_bytes = bytes_u32(&words);
        let hp_bytes = bytes_u16(&hp);
        let candidates = Candidates {
            words: &words_bytes,
            projected: &hp_bytes,
            topk: 16,
            rank: 256,
            predecessor: &[],
            successor: &[],
            ..Candidates::default()
        };
        let r = parsed(&Round {
            stream: "n15",
            position: 1,
            pending: 0,
            offered: 0,
            nodes: &[],
            parents: &[],
            own: &[],
            accepted_rows: &[],
            accepted_tokens: &[],
            candidates,
            ..Round::default()
        });
        assert_eq!(15, r.candidates.len());
        assert_eq!(256, r.rank);
        assert_eq!(16, r.topk);
        for (i, row) in r.candidates.iter().enumerate() {
            let w = &words[i * LP_WORDS..][..LP_WORDS];
            assert_eq!(&w[2..18], row.ids.as_slice());
            assert_eq!(&w[22..38], row.unary.as_slice());
        }
        assert_eq!(0, r.frontier.len());
    }

    /// Mirrors `cuda_draft_trace_test.zig:174`: writer rejects inconsistent
    /// lengths, offered counts and frontier values.
    #[test]
    fn writer_rejects_inconsistent_lengths_offered_counts_and_frontier_values() {
        let words = vec![0u32; LP_WORDS];
        let hp = [0u16; 4];
        let words_bytes = bytes_u32(&words);
        let hp_bytes = bytes_u16(&hp);
        let candidates = Candidates {
            words: &words_bytes,
            projected: &hp_bytes,
            topk: 3,
            predecessor: &[],
            successor: &[],
            rank: 4,
            ..Candidates::default()
        };
        let valid = Round {
            stream: "bad",
            position: 0,
            pending: 0,
            offered: 0,
            nodes: &[],
            parents: &[],
            own: &[],
            accepted_rows: &[],
            accepted_tokens: &[],
            candidates,
            ..Round::default()
        };
        let mut text = Vec::new();
        let mut bad = valid.clone();
        bad.offered = 1;
        assert!(matches!(
            write_record(&mut text, &bad),
            Err(Error::BadDraftTrace)
        ));
        let frontier = [GrowNode {
            sequence: 0,
            parent: -1,
            token: 41,
            row: 0,
            own: 0.0,
            cost: 0.0,
        }];
        let mut bad = valid.clone();
        bad.frontier = &frontier;
        assert!(matches!(
            write_record(&mut text, &bad),
            Err(Error::BadDraftTrace)
        ));
        let bad_nodes = [41u32];
        let mut bad = valid.clone();
        bad.nodes = &bad_nodes;
        assert!(matches!(
            write_record(&mut text, &bad),
            Err(Error::BadDraftTrace)
        ));
        let bad_own = [0.0f64];
        let mut bad = valid.clone();
        bad.own = &bad_own;
        assert!(matches!(
            write_record(&mut text, &bad),
            Err(Error::BadDraftTrace)
        ));
        let bad_sequence = [GrowNode {
            sequence: 1,
            parent: -1,
            token: 41,
            row: 0,
            own: 0.0,
            cost: 0.0,
        }];
        let mut bad = valid.clone();
        bad.frontier = &bad_sequence;
        assert!(matches!(
            write_record(&mut text, &bad),
            Err(Error::BadDraftTrace)
        ));
        let inf_frontier = [GrowNode {
            sequence: 0,
            parent: -1,
            token: 41,
            row: 0,
            own: f64::INFINITY,
            cost: 0.0,
        }];
        let mut bad = valid;
        bad.frontier = &inf_frontier;
        assert!(matches!(
            write_record(&mut text, &bad),
            Err(Error::BadDraftTrace)
        ));
    }

    /// Mirrors `cuda_draft_trace_test.zig:211`: actual grow JSONL serializes
    /// every insertion and exact priority.
    #[test]
    fn actual_grow_jsonl_serializes_every_insertion_and_exact_priority() {
        let mut words = vec![0u32; 2 * LP_WORDS];
        let unary = [[3.0f32, 1.0, 0.0, -1.0], [2.0, 2.0, -5.0, -5.0]];
        for row in 0..2 {
            for j in 0..4 {
                words[row * LP_WORDS + 2 + j] = (10 * row + j) as u32;
                words[row * LP_WORDS + 2 + draft_tree::LP_TOP + j] = unary[row][j].to_bits();
            }
        }
        let zeros = [0u16; 32];
        let words_bytes = bytes_u32(&words);
        let projected = bytes_u16(&zeros[..2]);
        let candidates = Candidates {
            words: &words_bytes,
            projected: &projected,
            topk: 4,
            rank: 1,
            predecessor: &zeros,
            successor: &zeros,
            ..Candidates::default()
        };
        let mut nodes = [0u32; 6];
        let mut parents = [0i32; 6];
        let mut own = [0f64; 6];
        let mut captured = [EMPTY_NODE; draft_tree::BRANCH * 65];
        let mut capture = GrowTrace::new(&mut captured);
        let grown = draft_tree::grow_traced::<64>(
            &candidates,
            5,
            2,
            6,
            &mut nodes,
            &mut parents,
            &mut own,
            &mut capture,
        );
        let frontier: Vec<GrowNode> = capture.nodes[..capture.len].to_vec();
        let expected = capture.expected;
        let r = parsed(&Round {
            stream: "actual-grow",
            position: 20,
            pending: 5,
            offered: grown,
            nodes: &nodes[..grown],
            parents: &parents[..grown],
            own: &own[..grown],
            accepted_rows: &[],
            accepted_tokens: &[],
            frontier: &frontier,
            frontier_expected: expected,
            candidates,
            ..Round::default()
        });
        assert_eq!(capture.len as u32, r.frontier_count.expect("count"));
        assert_eq!(expected as u32, r.frontier_expected.expect("expected"));
        assert_eq!(capture.len, r.frontier.len());
        for (want, actual) in frontier.iter().zip(&r.frontier) {
            assert_eq!(want.sequence, actual.sequence);
            assert_eq!(want.parent, actual.parent);
            assert_eq!(want.token, actual.token);
            assert_eq!(want.row as u32, actual.row);
            assert_eq!(bits(want.own), actual.own);
            assert_eq!(bits(want.cost), actual.cost);
        }
    }

    /// Mirrors `cuda_draft_trace_test.zig:266`: a held snapshot survives
    /// another hold reusing shared staging.
    #[test]
    fn held_snapshot_survives_another_hold_reusing_shared_staging() {
        let words: [u32; 2 * LP_WORDS] = std::array::from_fn(|i| (1000 + i * 17) as u32);
        let hp: [u16; 8] = [
            0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc0, 0x0001,
        ];
        let mut captured = [
            GrowNode {
                sequence: 0,
                parent: -1,
                token: 41,
                row: 0,
                own: -0.0,
                cost: 0.0,
            },
            GrowNode {
                sequence: 1,
                parent: -1,
                token: 40,
                row: 0,
                own: -2.0,
                cost: 2.0,
            },
        ];
        let mut words_bytes = bytes_u32(&words);
        let mut hp_bytes = bytes_u16(&hp);
        let capture_len = captured.len();
        let candidates = Candidates {
            words: &words_bytes,
            projected: &hp_bytes,
            topk: 3,
            rank: 4,
            predecessor: &[],
            successor: &[],
            ..Candidates::default()
        };
        let mut snapshot: Snapshot<2> = Snapshot::default();
        {
            let capture = GrowTrace {
                nodes: &mut captured,
                len: capture_len,
                expected: capture_len,
                overflow: false,
            };
            snapshot
                .save(
                    candidates,
                    &capture,
                    16,
                    40,
                    Some(LanesSampling {
                        seed: 1234,
                        temperature: 0.75,
                        ..LanesSampling::default()
                    }),
                )
                .unwrap();
        }

        fn emit<W: Write, const N: usize>(out: &mut W, s: &Snapshot<N>) -> Result<(), Error> {
            write_record(
                out,
                &Round {
                    stream: "first",
                    position: s.position,
                    pending: s.pending,
                    offered: 0,
                    nodes: &[],
                    parents: &[],
                    own: &[],
                    accepted_rows: &[],
                    accepted_tokens: &[],
                    candidates: s.candidates(&[], &[]),
                    frontier: s.frontier(),
                    frontier_expected: s.frontier_expected,
                    sampling: s.sampling,
                    ..Round::default()
                },
            )
        }

        let mut before = Vec::new();
        emit(&mut before, &snapshot).unwrap();
        // A different stream's hold reuses the staged rows and capture before
        // the first absorb.
        let old_words = words_bytes.clone();
        let new_words: Vec<u32> = (0..2 * LP_WORDS).map(|i| (9000 + i * 31) as u32).collect();
        words_bytes = bytes_u32(&new_words);
        hp_bytes.fill(0x34);
        captured[0].token = 999;
        captured[0].cost = 99.0;
        assert_ne!(words_bytes, old_words);
        assert_eq!(hp_bytes[0], 0x34);
        assert_eq!((captured[0].token, captured[0].cost), (999, 99.0));
        let mut after = Vec::new();
        emit(&mut after, &snapshot).unwrap();
        snapshot.deinit();
        assert_eq!(before, after);
    }

    /// Mirrors `cuda_draft_trace_test.zig:322`: no environment path means no
    /// file and no logger.
    #[test]
    fn no_environment_path_means_no_file_and_no_logger() {
        assert!(open_path(None).expect("none").is_none());
        assert!(open_path(Some("")).expect("blank").is_none());
        let root = std::env::temp_dir().join(format!(
            "tf-q35-draft-trace-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("rounds.jsonl");
        let path_text = path.to_string_lossy().into_owned();
        let mut slot = open_path(Some(&path_text)).expect("open path");
        assert!(slot.is_some());
        drop(&mut slot);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(0, bytes.len());
        let _ = std::fs::remove_dir_all(&root);
    }
}
