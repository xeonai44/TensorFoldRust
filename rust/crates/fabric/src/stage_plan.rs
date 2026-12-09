//! Rank 0's round plan (its streams in a fixed order and the round's chunk
//! cuts) and the layout of a rows frame.
//!
//! Port of `zig/src/fabric/stage/plan.zig` (233 lines) — the plan payload
//! half: the records, the writer and the checked view. The rows layout
//! (its `Rows`/`checkRows` over the boot boundary) lands with `boot`.

use crate::stage_boot::Boundary;
use crate::stage_frame::{self as frame, Kind};
use crate::stage_payload::{self as payload, get32, put32, Message, PayloadError};

/// The plan's fixed part, and each stream's entry after it; the cuts (4 bytes
/// each) follow the streams.
pub const PLAN_FIXED: usize = 24;
pub const STREAM_SIZE: usize = 28;

/// A round's rows: a window (each row's state recorded) or a prompt chunk's
/// rows (upstream plan.zig:15 Mode).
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

/// What a round does with a stream (upstream plan.zig:18 Op).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    #[default]
    Open = 1,
    Continue = 2,
    Close = 3,
    Cancel = 4,
    Resume = 5,
}

impl Op {
    fn of(code: u8) -> Option<Op> {
        match code {
            1 => Some(Op::Open),
            2 => Some(Op::Continue),
            3 => Some(Op::Close),
            4 => Some(Op::Cancel),
            5 => Some(Op::Resume),
            _ => None,
        }
    }
}

/// One stream's part of a round (upstream plan.zig:21 Stream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stream {
    pub id: u32,
    pub op: Op,
    /// The position of the stream's first row this round, and its rows (0 for
    /// close and cancel).
    pub first: u32,
    pub rows: u32,
    /// The previous verify's accepted count: every stage rolls back to it.
    pub accepted: u32,
    /// For `resume`, the kept prompt state's position; 0 otherwise.
    pub resume_at: u32,
    /// The slot's state generation (0 for `open`).
    pub generation: u32,
}

/// A stage refuses a stream whose generation is not its slot's
/// (upstream plan.zig:36 sameGeneration).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OtherGeneration;

impl std::fmt::Display for OtherGeneration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherGeneration")
    }
}

impl std::error::Error for OtherGeneration {}

pub fn same_generation(own: u32, s: &Stream) -> Result<(), OtherGeneration> {
    if s.generation != own {
        return Err(OtherGeneration);
    }
    Ok(())
}

/// What a stage takes in one plan (upstream plan.zig:41 Limits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub streams: u32,
    pub rows: u32,
    pub context: u32,
}

/// The plan refusals (upstream plan.zig:51 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanError {
    Payload(PayloadError),
    TooManyStreams,
    UnorderedStreams,
    BadOp,
    BadOpen,
    BadResume,
    RowsOnClose,
    PastContext,
    TooManyRows,
    BadTotal,
    BadCut,
    BadMode,
    BadLength,
    BadReserved,
    NoRoom,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Payload(e) => write!(f, "{e}"),
            other => f.write_str(match other {
                PlanError::TooManyStreams => "TooManyStreams",
                PlanError::UnorderedStreams => "UnorderedStreams",
                PlanError::BadOp => "BadOp",
                PlanError::BadOpen => "BadOpen",
                PlanError::BadResume => "BadResume",
                PlanError::RowsOnClose => "RowsOnClose",
                PlanError::PastContext => "PastContext",
                PlanError::TooManyRows => "TooManyRows",
                PlanError::BadTotal => "BadTotal",
                PlanError::BadCut => "BadCut",
                PlanError::BadMode => "BadMode",
                PlanError::BadLength => "BadLength",
                PlanError::BadReserved => "BadReserved",
                PlanError::NoRoom => "NoRoom",
                _ => unreachable!(),
            }),
        }
    }
}

impl std::error::Error for PlanError {}

impl From<PayloadError> for PlanError {
    fn from(e: PayloadError) -> Self {
        PlanError::Payload(e)
    }
}

/// The plan's bytes for `streams` and `cuts`.
pub fn plan_size(streams: usize, cuts: usize) -> usize {
    PLAN_FIXED + STREAM_SIZE * streams + 4 * cuts
}

/// The plan's bytes at the start of `out`, unchecked (upstream plan.zig:70
/// write).
pub fn write<'a>(
    streams: &[Stream],
    cuts: &[u32],
    out: &'a mut [u8],
) -> Result<&'a mut [u8], PlanError> {
    write_mode(Mode::Window, streams, cuts, out)
}

/// `write` for a round of `mode` (upstream plan.zig:75 writeMode).
pub fn write_mode<'a>(
    mode: Mode,
    streams: &[Stream],
    cuts: &[u32],
    out: &'a mut [u8],
) -> Result<&'a mut [u8], PlanError> {
    let n = plan_size(streams.len(), cuts.len());
    if out.len() < n {
        return Err(PlanError::NoRoom);
    }
    let p = &mut out[..n];
    p.fill(0);
    payload::put(p, Message::Plan);
    put32(p, 8, streams.len() as u32);
    put32(p, 12, cuts.len() as u32);
    let mut total: u32 = 0;
    for (i, s) in streams.iter().enumerate() {
        let at = PLAN_FIXED + STREAM_SIZE * i;
        put32(p, at, s.id);
        p[at + 4] = s.op as u8;
        put32(p, at + 8, s.first);
        put32(p, at + 12, s.rows);
        put32(p, at + 16, s.accepted);
        put32(p, at + 20, s.resume_at);
        put32(p, at + 24, s.generation);
        total = total.wrapping_add(s.rows);
    }
    put32(p, 16, total);
    p[20] = mode as u8;
    for (i, c) in cuts.iter().enumerate() {
        put32(p, PLAN_FIXED + STREAM_SIZE * streams.len() + 4 * i, *c);
    }
    Ok(p)
}

/// The plan's bytes, refused unless a stage with `limits` would take them
/// (upstream plan.zig:102 encode).
pub fn encode<'a>(
    streams: &[Stream],
    cuts: &[u32],
    limits: Limits,
    out: &'a mut [u8],
) -> Result<&'a mut [u8], PlanError> {
    encode_mode(Mode::Window, streams, cuts, limits, out)
}

/// `encode` for a round of `mode` (upstream plan.zig:107 encodeMode).
pub fn encode_mode<'a>(
    mode: Mode,
    streams: &[Stream],
    cuts: &[u32],
    limits: Limits,
    out: &'a mut [u8],
) -> Result<&'a mut [u8], PlanError> {
    if streams.len() > limits.streams as usize {
        return Err(PlanError::TooManyStreams);
    }
    let p = write_mode(mode, streams, cuts, out)?;
    decode(p, limits)?;
    Ok(p)
}

/// A checked plan: a view of its payload (upstream plan.zig:115 Plan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan<'a> {
    pub bytes: &'a [u8],
    pub streams: u32,
    pub cuts: u32,
    /// The rows the round's rows frames carry: the sum of every stream's rows.
    pub rows: u32,
    pub mode: Mode,
}

impl Plan<'_> {
    pub fn stream(&self, i: usize) -> Stream {
        let at = PLAN_FIXED + STREAM_SIZE * i;
        let b = self.bytes;
        Stream {
            id: get32(b, at),
            op: Op::of(b[at + 4]).expect("decoded"),
            first: get32(b, at + 8),
            rows: get32(b, at + 12),
            accepted: get32(b, at + 16),
            resume_at: get32(b, at + 20),
            generation: get32(b, at + 24),
        }
    }

    pub fn cut(&self, i: usize) -> u32 {
        get32(self.bytes, PLAN_FIXED + STREAM_SIZE * self.streams as usize + 4 * i)
    }

    /// A plan with no streams: the keep-alive.
    pub fn keep_alive(&self) -> bool {
        self.streams == 0
    }
}

/// A plan from `p`, every count checked against its length before any read,
/// and every stream against `limits` (upstream plan.zig:148 decode).
pub fn decode(p: &[u8], limits: Limits) -> Result<Plan<'_>, PlanError> {
    payload::expect(p, Message::Plan)?;
    if p.len() < PLAN_FIXED {
        return Err(PlanError::BadLength);
    }
    let n: u64 = get32(p, 8) as u64;
    let c: u64 = get32(p, 12) as u64;
    if p.len() as u64 != PLAN_FIXED as u64 + STREAM_SIZE as u64 * n + 4 * c {
        return Err(PlanError::BadLength);
    }
    if p[21] != 0 || p[22] != 0 || p[23] != 0 {
        return Err(PlanError::BadReserved);
    }
    let mode = Mode::of(p[20]).ok_or(PlanError::BadMode)?;
    if n == 0 && mode != Mode::Window {
        // a keep-alive runs no rows
        return Err(PlanError::BadMode);
    }
    if n > limits.streams as u64 {
        return Err(PlanError::TooManyStreams);
    }
    let plan = Plan {
        bytes: p,
        streams: n as u32,
        cuts: c as u32,
        rows: get32(p, 16),
        mode,
    };
    let mut sum: u64 = 0;
    for i in 0..plan.streams as usize {
        let at = PLAN_FIXED + STREAM_SIZE * i;
        if p[at + 5] != 0 || p[at + 6] != 0 || p[at + 7] != 0 {
            return Err(PlanError::BadReserved);
        }
        if Op::of(p[at + 4]).is_none() {
            return Err(PlanError::BadOp);
        }
        let s = plan.stream(i);
        if i > 0 && s.id <= plan.stream(i - 1).id {
            return Err(PlanError::UnorderedStreams);
        }
        match s.op {
            Op::Open => {
                if s.first != 0 || s.accepted != 0 || s.generation != 0 {
                    return Err(PlanError::BadOpen);
                }
            }
            Op::Close | Op::Cancel => {
                if s.rows != 0 {
                    return Err(PlanError::RowsOnClose);
                }
            }
            Op::Continue => {}
            Op::Resume => {
                if s.resume_at == 0 || s.resume_at > s.first {
                    return Err(PlanError::BadResume);
                }
            }
        }
        if s.op != Op::Resume && s.resume_at != 0 {
            return Err(PlanError::BadResume);
        }
        if s.first as u64 + s.rows as u64 > limits.context as u64 {
            return Err(PlanError::PastContext);
        }
        sum += s.rows as u64;
        if sum > limits.rows as u64 {
            return Err(PlanError::TooManyRows);
        }
    }
    if sum != plan.rows as u64 {
        return Err(PlanError::BadTotal);
    }
    for i in 0..plan.cuts as usize {
        let at = plan.cut(i);
        if at == 0 || at >= plan.rows || (i > 0 && at <= plan.cut(i - 1)) {
            return Err(PlanError::BadCut);
        }
    }
    Ok(plan)
}


/// The rows payload's refusals (upstream plan.zig:185 RowsError).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowsError {
    BadRowDtype,
    TooLarge,
    WrongKind,
    OtherRowCount,
    OtherRowBytes,
}

impl std::fmt::Display for RowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RowsError::BadRowDtype => "BadRowDtype",
            RowsError::TooLarge => "TooLarge",
            RowsError::WrongKind => "WrongKind",
            RowsError::OtherRowCount => "OtherRowCount",
            RowsError::OtherRowBytes => "OtherRowBytes",
        })
    }
}

impl std::error::Error for RowsError {}

/// A rows payload: `planes` x `rows` x `hidden` values, plane-major in plan
/// order, then `rows` x `draft_width` fp32 (upstream plan.zig:188 Rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub rows: u32,
    pub boundary: Boundary,
    pub row_bytes: u64,
    pub plane_bytes: u64,
    pub taps_bytes: u64,
}

impl Rows {
    /// The layout of a rows payload, every product checked (upstream
    /// plan.zig:195 of).
    pub fn of(b: Boundary, rows: u32) -> Result<Rows, RowsError> {
        let el = b.row_dtype.bytes().ok_or(RowsError::BadRowDtype)? as u64;
        let row = b.hidden as u64 * el;
        let plane = row.checked_mul(rows as u64).ok_or(RowsError::TooLarge)?;
        let taps = (b.draft_width as u64)
            .checked_mul(4)
            .and_then(|n| n.checked_mul(rows as u64))
            .ok_or(RowsError::TooLarge)?;
        let planes = plane.checked_mul(b.planes as u64).ok_or(RowsError::TooLarge)?;
        planes.checked_add(taps).ok_or(RowsError::TooLarge)?;
        Ok(Rows {
            rows,
            boundary: b,
            row_bytes: row,
            plane_bytes: plane,
            taps_bytes: taps,
        })
    }

    /// Where row `row` of plane `plane` starts.
    pub fn row_offset(&self, plane: u32, row: u32) -> u64 {
        assert!(
            plane < self.boundary.planes as u32 && row < self.rows,
            "a row in a plane"
        );
        self.plane_bytes * plane as u64 + self.row_bytes * row as u64
    }

    /// Where the tap partial sums start (the end of the last plane).
    pub fn taps_offset(&self) -> u64 {
        self.plane_bytes * self.boundary.planes as u64
    }

    /// Where row `row`'s sum starts.
    pub fn tap_offset(&self, row: u32) -> u64 {
        assert!(row < self.rows && self.boundary.draft_width > 0, "a tapped row");
        self.taps_offset() + self.boundary.draft_width as u64 * 4 * row as u64
    }

    pub fn total(&self) -> u64 {
        self.taps_offset() + self.taps_bytes
    }
}

/// A received rows frame's header against the round's plan and the
/// boundary: its rows and its bytes (upstream plan.zig:227 checkRows).
pub fn check_rows(h: frame::Header, p: Plan<'_>, b: Boundary) -> Result<Rows, RowsError> {
    if h.kind != Kind::Rows {
        return Err(RowsError::WrongKind);
    }
    if h.rows != p.rows {
        return Err(RowsError::OtherRowCount);
    }
    let r = Rows::of(b, p.rows)?;
    if h.bytes != r.total() {
        return Err(RowsError::OtherRowBytes);
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage_payload::Dtype;

    fn limits() -> Limits {
        Limits {
            streams: 4,
            rows: 64,
            context: 4096,
        }
    }

    #[test]
    fn a_plan_round_trips_and_every_stream_rule_refuses_its_bad_record() {
        let streams = [
            Stream { id: 1, op: Op::Open, first: 0, rows: 3, accepted: 0, resume_at: 0, generation: 0 },
            Stream { id: 5, op: Op::Continue, first: 3, rows: 4, accepted: 2, resume_at: 0, generation: 1 },
        ];
        let cuts = [2u32, 5];
        let mut buf = [0u8; 128];
        let p = encode(&streams, &cuts, limits(), &mut buf).unwrap();
        let plan = decode(p, limits()).unwrap();
        assert_eq!(plan.streams, 2);
        assert_eq!(plan.cuts, 2);
        assert_eq!(plan.rows, 7);
        assert_eq!(plan.mode, Mode::Window);
        assert_eq!(plan.stream(1), streams[1]);
        assert_eq!(plan.cut(0), 2);
        assert_eq!(plan.cut(1), 5);
        assert!(!plan.keep_alive());

        let bad = |streams: &[Stream], cuts: &[u32], want: PlanError| {
            let mut buf = [0u8; 256];
            let _ = write(streams, cuts, &mut buf).unwrap();
            assert_eq!(decode(&buf[..plan_size(streams.len(), cuts.len())], limits()).err(), Some(want), "{want}");
        };
        // unordered ids
        bad(&[
            Stream { id: 2, op: Op::Open, first: 0, rows: 1, ..Stream::default() },
            Stream { id: 1, op: Op::Open, first: 0, rows: 1, ..Stream::default() },
        ], &[], PlanError::UnorderedStreams);
        // an open that already has rows or a generation
        bad(&[Stream { id: 1, op: Op::Open, first: 1, rows: 1, ..Stream::default() }], &[], PlanError::BadOpen);
        // rows on a close
        bad(&[Stream { id: 1, op: Op::Close, rows: 1, ..Stream::default() }], &[], PlanError::RowsOnClose);
        // a resume without its position, or with one past first
        bad(&[Stream { id: 1, op: Op::Resume, first: 5, rows: 1, resume_at: 0, ..Stream::default() }], &[], PlanError::BadResume);
        bad(&[Stream { id: 1, op: Op::Resume, first: 5, rows: 1, resume_at: 6, ..Stream::default() }], &[], PlanError::BadResume);
        // a resume position on another op
        bad(&[Stream { id: 1, op: Op::Continue, first: 0, rows: 1, resume_at: 2, ..Stream::default() }], &[], PlanError::BadResume);
        // past the context
        bad(&[Stream { id: 1, op: Op::Continue, first: 4096, rows: 1, ..Stream::default() }], &[], PlanError::PastContext);
        // too many rows
        bad(&[Stream { id: 1, op: Op::Continue, first: 0, rows: 65, ..Stream::default() }], &[], PlanError::TooManyRows);
        // cuts out of order or past the rows
        bad(&streams, &[5, 2], PlanError::BadCut);
        bad(&streams, &[8], PlanError::BadCut);
        bad(&streams, &[0], PlanError::BadCut);
    }

    #[test]
    fn the_writer_is_unchecked_and_the_mode_rules_hold() {
        // a bad stream still writes (the fixtures plant them with this)
        let mut buf = [0u8; 64];
        let bad = [Stream { id: 1, op: Op::Close, rows: 9, ..Stream::default() }];
        assert!(write(&bad, &[], &mut buf).is_ok());
        assert_eq!(decode(&buf[..plan_size(1, 0)], limits()).err(), Some(PlanError::RowsOnClose));
        // a keep-alive (no streams) runs no rows: a prompt mode refuses
        let mut buf = [0u8; 64];
        write_mode(Mode::Prompt, &[], &[], &mut buf).unwrap();
        assert_eq!(decode(&buf[..PLAN_FIXED], limits()).err(), Some(PlanError::BadMode));
        // a window keep-alive decodes
        let mut buf = [0u8; 64];
        write(&[], &[], &mut buf).unwrap();
        assert!(decode(&buf[..PLAN_FIXED], limits()).unwrap().keep_alive());
        // a too-short out refuses
        assert_eq!(write(&bad, &[], &mut [0u8; 8]).err(), Some(PlanError::NoRoom));
        // a reserved byte refuses
        let mut buf = [0u8; 64];
        let streams = [Stream { id: 1, op: Op::Continue, first: 0, rows: 1, ..Stream::default() }];
        write(&streams, &[], &mut buf).unwrap();
        buf[23] = 1;
        assert_eq!(decode(&buf[..plan_size(1, 0)], limits()).err(), Some(PlanError::BadReserved));
        // the bad total refuses (the header's rows disagree with the streams)
        buf[23] = 0;
        buf[16] = 9;
        assert_eq!(decode(&buf[..plan_size(1, 0)], limits()).err(), Some(PlanError::BadTotal));
    }

    #[test]
    fn the_rows_layout_is_plane_major_then_the_taps() {
        let b = Boundary { hidden: 256, row_dtype: Dtype::Bf16, planes: 2, draft_width: 4 };
        let r = Rows::of(b, 3).unwrap();
        assert_eq!(r.row_bytes, 512);
        assert_eq!(r.plane_bytes, 1536);
        assert_eq!(r.taps_bytes, 4 * 4 * 3);
        assert_eq!(r.row_offset(1, 2), 1536 + 1024);
        assert_eq!(r.taps_offset(), 3072);
        assert_eq!(r.tap_offset(2), 3072 + 4 * 4 * 2);
        assert_eq!(r.total(), 3072 + 48);
        // a packed row dtype has no whole byte
        let packed = Boundary { row_dtype: Dtype::Nvfp4, ..b };
        assert_eq!(Rows::of(packed, 1), Err(RowsError::BadRowDtype));
        // the widest rows at the widest count overflow
        let big = Boundary { hidden: u32::MAX, ..b };
        assert_eq!(Rows::of(big, u32::MAX), Err(RowsError::TooLarge));
        // the header check
        let mut buf = [0u8; 128];
        let streams = [Stream { id: 1, op: Op::Continue, first: 0, rows: 3, ..Stream::default() }];
        let p = encode(&streams, &[], limits(), &mut buf).unwrap();
        let plan = decode(p, limits()).unwrap();
        let h = frame::Header { kind: Kind::Rows, round: 1, rows: 3, bytes: r.total() };
        assert_eq!(check_rows(h, plan, b), Ok(r));
        let wrong = frame::Header { bytes: r.total() - 1, ..h };
        assert_eq!(check_rows(wrong, plan, b), Err(RowsError::OtherRowBytes));
        let kind = frame::Header { kind: Kind::Plan, ..h };
        assert_eq!(check_rows(kind, plan, b), Err(RowsError::WrongKind));
        let count = frame::Header { rows: 2, ..h };
        assert_eq!(check_rows(count, plan, b), Err(RowsError::OtherRowCount));
    }
}
