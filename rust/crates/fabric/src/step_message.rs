//! A whole step message: the header and its sections, written by a leader and
//! checked by every receiver.
//!
//! Port of `zig/src/fabric/step/message.zig` (338 lines).

use crate::step_header::{self, Header, HeaderError, Kind, Mode};
use crate::step_section::{self, Id, Section};

/// What a leader writes; every slice may be empty, and an empty slice writes
/// no section.
///
/// Upstream: `message.zig:13  pub const Message`.
#[derive(Clone, Copy, Default)]
pub struct Message<'a> {
    /// Its kind, mode, round, group, family and family flags; `sections`,
    /// `streams`, `rows` and `bytes` are computed.
    pub header: Header,
    pub streams: &'a [step_section::Stream],
    pub tokens: &'a [u32],
    pub cuts: &'a [u32],
    pub sampling: &'a [step_section::Sampling],
    pub pages: &'a [step_section::Patch<'a>],
    pub copies: &'a [step_section::Copy],
    pub snapshots: &'a [step_section::Snapshot],
    pub rows: &'a [step_section::RowEntry],
    pub family: &'a [u8],
    /// Write section 1 even with no stream (a row map of count 0).
    pub streams_section: bool,
}

/// What a receiver takes in one message: the transport's byte cap and the
/// shapes it serves.
///
/// Upstream: `message.zig:30  pub const Limits`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub bytes: u64,
    pub streams: u32,
    pub rows: u32,
    pub context: u32,
}

/// Why a message was not written or taken.
///
/// Upstream: `message.zig:32  pub const Error` (the header's refusals flat
/// with the message's own).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotStepHeader,
    BadVersion,
    BadKind,
    BadMode,
    BadReserved,
    OtherRound,
    OtherGroup,
    BadLength,
    TooLarge,
    BadSectionVersion,
    UnknownSection,
    UnorderedSections,
    BadSections,
    BothRowMaps,
    BadStreams,
    TooManyStreams,
    BadOp,
    BadOpen,
    BadResume,
    RowsOnClose,
    PastContext,
    TooManyRows,
    BadTotal,
    RowsOffRound,
    SectionsOffRound,
    BadTokens,
    BadCut,
    BadSampling,
    BadPages,
    BadSnapshotOp,
    BadSnapshot,
    NoRoom,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotStepHeader => "NotStepHeader",
            Error::BadVersion => "BadVersion",
            Error::BadKind => "BadKind",
            Error::BadMode => "BadMode",
            Error::BadReserved => "BadReserved",
            Error::OtherRound => "OtherRound",
            Error::OtherGroup => "OtherGroup",
            Error::BadLength => "BadLength",
            Error::TooLarge => "TooLarge",
            Error::BadSectionVersion => "BadSectionVersion",
            Error::UnknownSection => "UnknownSection",
            Error::UnorderedSections => "UnorderedSections",
            Error::BadSections => "BadSections",
            Error::BothRowMaps => "BothRowMaps",
            Error::BadStreams => "BadStreams",
            Error::TooManyStreams => "TooManyStreams",
            Error::BadOp => "BadOp",
            Error::BadOpen => "BadOpen",
            Error::BadResume => "BadResume",
            Error::RowsOnClose => "RowsOnClose",
            Error::PastContext => "PastContext",
            Error::TooManyRows => "TooManyRows",
            Error::BadTotal => "BadTotal",
            Error::RowsOffRound => "RowsOffRound",
            Error::SectionsOffRound => "SectionsOffRound",
            Error::BadTokens => "BadTokens",
            Error::BadCut => "BadCut",
            Error::BadSampling => "BadSampling",
            Error::BadPages => "BadPages",
            Error::BadSnapshotOp => "BadSnapshotOp",
            Error::BadSnapshot => "BadSnapshot",
            Error::NoRoom => "NoRoom",
        })
    }
}

impl std::error::Error for Error {}

impl From<HeaderError> for Error {
    fn from(e: HeaderError) -> Self {
        match e {
            HeaderError::NotStepHeader => Error::NotStepHeader,
            HeaderError::BadVersion => Error::BadVersion,
            HeaderError::BadKind => Error::BadKind,
            HeaderError::BadMode => Error::BadMode,
            HeaderError::BadReserved => Error::BadReserved,
            HeaderError::OtherRound => Error::OtherRound,
            HeaderError::OtherGroup => Error::OtherGroup,
        }
    }
}

fn count(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::TooLarge)
}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::TooLarge)
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::TooLarge)
}

/// One section's bytes: prefix, entries and padding; 0 when absent.
fn section_size(present: bool, body: u64) -> Result<u64, Error> {
    if !present {
        return Ok(0);
    }
    add(
        step_section::PREFIX as u64,
        step_section::padded(body).ok_or(Error::TooLarge)?,
    )
}

fn pages_body(pages: &[step_section::Patch<'_>]) -> Result<u64, Error> {
    let mut n: u64 = 0;
    for p in pages {
        n = add(n, add(step_section::PATCH_FIXED as u64, mul(4, u64::from(count(p.ids.len())?))?)?)?;
    }
    Ok(n)
}

/// The message's bytes: the header, then each present section's prefix, entries
/// and padding.
///
/// Upstream: `message.zig:84  pub fn size`.
///
/// # Errors
/// [`Error::TooLarge`] when a count or the total passes its width.
pub fn size(m: &Message<'_>) -> Result<u64, Error> {
    let mut n: u64 = step_header::SIZE as u64;
    n = add(
        n,
        section_size(
            !m.streams.is_empty() || m.streams_section,
            mul(step_section::STREAM_SIZE as u64, u64::from(count(m.streams.len())?))?,
        )?,
    )?;
    n = add(
        n,
        section_size(!m.tokens.is_empty(), mul(4, u64::from(count(m.tokens.len())?))?)?,
    )?;
    n = add(
        n,
        section_size(!m.cuts.is_empty(), mul(4, u64::from(count(m.cuts.len())?))?)?,
    )?;
    n = add(
        n,
        section_size(
            !m.sampling.is_empty(),
            mul(step_section::SAMPLING_SIZE as u64, u64::from(count(m.sampling.len())?))?,
        )?,
    )?;
    let _ = count(m.pages.len())?;
    n = add(n, section_size(!m.pages.is_empty(), pages_body(m.pages)?)?)?;
    n = add(
        n,
        section_size(
            !m.copies.is_empty(),
            mul(step_section::COPY_SIZE as u64, u64::from(count(m.copies.len())?))?,
        )?,
    )?;
    n = add(
        n,
        section_size(
            !m.snapshots.is_empty(),
            mul(step_section::SNAPSHOT_SIZE as u64, u64::from(count(m.snapshots.len())?))?,
        )?,
    )?;
    n = add(
        n,
        section_size(
            !m.rows.is_empty(),
            mul(step_section::ROW_SIZE as u64, u64::from(count(m.rows.len())?))?,
        )?,
    )?;
    n = add(n, section_size(!m.family.is_empty(), u64::from(count(m.family.len())?))?)?;
    Ok(n)
}

/// Starts one section at `at`: its prefix written, its padded room zeroed;
/// returns where its entries start.
fn open(p: &mut [u8], at: &mut usize, id: Id, n: u32, body: usize, mask: &mut u32) -> usize {
    step_section::put_prefix(&mut p[*at..], id, n);
    let start = *at + step_section::PREFIX;
    let end = start
        + usize::try_from(step_section::padded(body as u64).expect("a body fits its padding"))
            .expect("a padded body fits a usize");
    p[start..end].fill(0);
    *at = end;
    *mask |= 1u32 << (id as u8);
    start
}

/// The message's bytes at the start of `out`, unchecked: [`encode`] checks
/// them, and the fixtures plant bad ones.
///
/// Upstream: `message.zig:111  pub fn write`.
///
/// # Errors
/// [`Error::NoRoom`] when `out` is shorter than the message, or
/// [`Error::TooLarge`].
pub fn write<'o>(m: &Message<'_>, out: &'o mut [u8]) -> Result<&'o [u8], Error> {
    let total = size(m)?;
    let total = usize::try_from(total).map_err(|_| Error::TooLarge)?;
    if out.len() < total {
        return Err(Error::NoRoom);
    }
    let p = &mut out[..total];
    let streams_map = !m.streams.is_empty() || m.streams_section; // the row map: section 1, else 8
    let mut rows: u64 = 0;
    if streams_map {
        for s in m.streams {
            rows += u64::from(s.rows);
        }
    } else {
        for r in m.rows {
            rows += u64::from(r.rows);
        }
    }
    if rows > u64::from(u32::MAX) {
        return Err(Error::TooLarge);
    }
    let mut mask: u32 = 0;
    let mut at: usize = step_header::SIZE;
    if streams_map {
        let b = open(
            p,
            &mut at,
            Id::Streams,
            count(m.streams.len())?,
            step_section::STREAM_SIZE * m.streams.len(),
            &mut mask,
        );
        for (i, s) in m.streams.iter().enumerate() {
            step_section::put_stream(&mut p[b + step_section::STREAM_SIZE * i..], *s);
        }
    }
    if !m.tokens.is_empty() {
        let b = open(p, &mut at, Id::Tokens, count(m.tokens.len())?, 4 * m.tokens.len(), &mut mask);
        for (i, v) in m.tokens.iter().enumerate() {
            step_section::put32(p, b + 4 * i, *v);
        }
    }
    if !m.cuts.is_empty() {
        let b = open(p, &mut at, Id::Cuts, count(m.cuts.len())?, 4 * m.cuts.len(), &mut mask);
        for (i, v) in m.cuts.iter().enumerate() {
            step_section::put32(p, b + 4 * i, *v);
        }
    }
    if !m.sampling.is_empty() {
        let b = open(
            p,
            &mut at,
            Id::Sampling,
            count(m.sampling.len())?,
            step_section::SAMPLING_SIZE * m.sampling.len(),
            &mut mask,
        );
        for (i, s) in m.sampling.iter().enumerate() {
            step_section::put_sampling(&mut p[b + step_section::SAMPLING_SIZE * i..], *s);
        }
    }
    if !m.pages.is_empty() {
        let body = usize::try_from(pages_body(m.pages)?).map_err(|_| Error::TooLarge)?;
        let mut b = open(p, &mut at, Id::Pages, count(m.pages.len())?, body, &mut mask);
        for x in m.pages {
            step_section::put_patch(&mut p[b..], *x);
            b += step_section::patch_size(x.ids.len() as u64) as usize;
        }
    }
    if !m.copies.is_empty() {
        let b = open(
            p,
            &mut at,
            Id::Copies,
            count(m.copies.len())?,
            step_section::COPY_SIZE * m.copies.len(),
            &mut mask,
        );
        for (i, c) in m.copies.iter().enumerate() {
            step_section::put_copy(&mut p[b + step_section::COPY_SIZE * i..], *c);
        }
    }
    if !m.snapshots.is_empty() {
        let b = open(
            p,
            &mut at,
            Id::Snapshots,
            count(m.snapshots.len())?,
            step_section::SNAPSHOT_SIZE * m.snapshots.len(),
            &mut mask,
        );
        for (i, s) in m.snapshots.iter().enumerate() {
            step_section::put_snapshot(&mut p[b + step_section::SNAPSHOT_SIZE * i..], *s);
        }
    }
    if !m.rows.is_empty() {
        let b = open(
            p,
            &mut at,
            Id::Rows,
            count(m.rows.len())?,
            step_section::ROW_SIZE * m.rows.len(),
            &mut mask,
        );
        for (i, r) in m.rows.iter().enumerate() {
            step_section::put_row(&mut p[b + step_section::ROW_SIZE * i..], *r);
        }
    }
    if !m.family.is_empty() {
        let b = open(p, &mut at, Id::Family, count(m.family.len())?, m.family.len(), &mut mask);
        p[b..][..m.family.len()].copy_from_slice(m.family);
    }
    debug_assert_eq!(at, p.len());
    let mut h = m.header;
    h.sections = mask;
    h.streams = if streams_map {
        count(m.streams.len())?
    } else {
        count(m.rows.len())?
    };
    h.rows = rows as u32;
    h.bytes = total as u64 - step_header::SIZE as u64;
    p[..step_header::SIZE].copy_from_slice(&step_header::encode_header(h));
    Ok(&out[..total])
}

/// The message's bytes at the start of `out`, refused unless a receiver with
/// `limits` would take them.
///
/// Upstream: `message.zig:173  pub fn encode`.
///
/// # Errors
/// [`Error::NoRoom`] when `out` is short, else as [`write`] and [`decode`].
pub fn encode<'o>(
    m: &Message<'_>,
    limits: Limits,
    out: &'o mut [u8],
) -> Result<&'o [u8], Error> {
    let p = write(m, out)?;
    decode(p, limits)?;
    Ok(p)
}

/// A checked message: a view of its bytes, nothing copied or allocated.
///
/// Upstream: `message.zig:180  pub const Step`.
#[derive(Clone, Copy)]
pub struct Step<'a> {
    pub header: Header,
    pub bytes: &'a [u8],
    pub sections: [Option<Section<'a>>; 16],
}

impl<'a> Step<'a> {
    pub fn get(&self, id: Id) -> Option<Section<'a>> {
        self.sections[id as usize]
    }

    /// The row map: section 1, else section 8, else none.
    pub fn row_map(&self) -> Option<Section<'a>> {
        self.get(Id::Streams).or_else(|| self.get(Id::Rows))
    }

    /// A `round` with no row map and no section: the ring's keep-alive.
    pub fn keep_alive(&self) -> bool {
        self.header.kind == Kind::Round && self.header.streams == 0 && self.header.sections == 0
    }

    /// Section 15's bytes, or none.
    pub fn family_bytes(&self) -> &'a [u8] {
        self.get(Id::Family).map(|f| f.body).unwrap_or(&[])
    }
}

/// The bytes one section's entries take, refused when they would not fit in
/// `rest`.
fn body_bytes(id: Id, n: u32, rest: &[u8]) -> Result<usize, Error> {
    let fixed: u64 = match id {
        Id::Streams => step_section::STREAM_SIZE as u64,
        Id::Tokens | Id::Cuts => 4,
        Id::Sampling => step_section::SAMPLING_SIZE as u64,
        Id::Copies => step_section::COPY_SIZE as u64,
        Id::Snapshots => step_section::SNAPSHOT_SIZE as u64,
        Id::Rows => step_section::ROW_SIZE as u64,
        Id::Family => 1,
        Id::Pages => return pages_bytes(n, rest),
    };
    let want = u64::from(n) * fixed; // u32 × at most 64 fits u64
    if want > rest.len() as u64 {
        return Err(Error::BadLength);
    }
    Ok(want as usize)
}

/// The pages body: `n` patches walked one by one, each bounded by what is left
/// before it is read.
fn pages_bytes(n: u32, rest: &[u8]) -> Result<usize, Error> {
    let mut at: u64 = 0;
    for _ in 0..n {
        if rest.len() as u64 - at < step_section::PATCH_FIXED as u64 {
            return Err(Error::BadLength);
        }
        let ids = step_section::get32(rest, (at + 8) as usize);
        at += step_section::PATCH_FIXED as u64;
        if rest.len() as u64 - at < 4 * u64::from(ids) {
            return Err(Error::BadLength);
        }
        at += 4 * u64::from(ids);
    }
    Ok(at as usize)
}

/// The sections from offset 64: each prefix, body and padding bounded by the
/// payload before it is read.
fn walk<'a>(p: &'a [u8], step: &mut Step<'a>) -> Result<u32, Error> {
    let mut at: usize = step_header::SIZE;
    let mut mask: u32 = 0;
    let mut last: u8 = 0;
    while at < p.len() {
        if p.len() - at < step_section::PREFIX {
            return Err(Error::BadLength);
        }
        if p[at + 1] != step_section::VERSION {
            return Err(Error::BadSectionVersion);
        }
        if p[at + 2] != 0 || p[at + 3] != 0 {
            return Err(Error::BadReserved);
        }
        let id = Id::of(p[at]).ok_or(Error::UnknownSection)?;
        if p[at] <= last {
            return Err(Error::UnorderedSections);
        }
        last = p[at];
        let n = step_section::get32(p, at + 4);
        let start = at + step_section::PREFIX;
        let body = body_bytes(id, n, &p[start..])?;
        let end = start + body;
        let pad = usize::try_from(
            step_section::padded(body as u64).expect("a body fits its padding") - body as u64,
        )
        .expect("padding fits a usize");
        if p.len() - end < pad {
            return Err(Error::BadLength);
        }
        if p[end..][..pad].iter().any(|&b| b != 0) {
            return Err(Error::BadReserved);
        }
        step.sections[p[at] as usize] = Some(Section { id, count: n, body: &p[start..end] });
        mask |= 1u32 << p[at];
        at = end + pad;
    }
    Ok(mask)
}

/// A step from `p`, every count bounded by its length before any read, and
/// every row against `limits`.
///
/// Upstream: `message.zig:262  pub fn decode`.
///
/// # Errors
/// The first check the bytes fail.
pub fn decode(p: &[u8], limits: Limits) -> Result<Step<'_>, Error> {
    if p.len() < step_header::SIZE {
        return Err(Error::BadLength);
    }
    let raw: &[u8; step_header::SIZE] =
        p[..step_header::SIZE].try_into().expect("the header's bytes");
    let h = step_header::decode_header(raw)?;
    if h.bytes > limits.bytes {
        return Err(Error::TooLarge);
    }
    if h.bytes != (p.len() - step_header::SIZE) as u64 {
        return Err(Error::BadLength);
    }
    let mut s = Step { header: h, bytes: p, sections: [None; 16] };
    if walk(p, &mut s)? != h.sections {
        return Err(Error::BadSections);
    }
    check_row_map(&s, limits)?;
    kind_rules(&s)?;
    section_rules(&s)?;
    Ok(s)
}

fn check_row_map(s: &Step<'_>, limits: Limits) -> Result<(), Error> {
    let h = s.header;
    if s.get(Id::Streams).is_some() && s.get(Id::Rows).is_some() {
        return Err(Error::BothRowMaps);
    }
    if s.row_map().map_or(0, |m| m.count) != h.streams {
        return Err(Error::BadStreams);
    }
    if h.streams > limits.streams {
        return Err(Error::TooManyStreams);
    }
    let mut sum: u64 = 0;
    if let Some(m) = s.get(Id::Streams) {
        for i in 0..m.count as usize {
            let e = &m.body[step_section::STREAM_SIZE * i..][..step_section::STREAM_SIZE];
            step_section::Op::try_of(e[4]).ok_or(Error::BadOp)?;
            if e[5] != 0 || e[6] != 0 || e[7] != 0 {
                return Err(Error::BadReserved);
            }
            let st = m.stream(i);
            match st.op {
                step_section::Op::Open => {
                    if st.first != 0 || st.accepted != 0 || st.generation != 0 {
                        return Err(Error::BadOpen);
                    }
                }
                step_section::Op::Close | step_section::Op::Cancel => {
                    if st.rows != 0 {
                        return Err(Error::RowsOnClose);
                    }
                }
                step_section::Op::Continue => {}
                step_section::Op::Resume => {
                    if st.resume_at == 0 || st.resume_at > st.first {
                        return Err(Error::BadResume);
                    }
                }
            }
            if st.op != step_section::Op::Resume && st.resume_at != 0 {
                return Err(Error::BadResume);
            }
            if u64::from(st.first) + u64::from(st.rows) > u64::from(limits.context) {
                return Err(Error::PastContext);
            }
            sum += u64::from(st.rows);
            if sum > u64::from(limits.rows) {
                return Err(Error::TooManyRows);
            }
        }
    }
    if let Some(m) = s.get(Id::Rows) {
        for i in 0..m.count as usize {
            sum += u64::from(m.row(i).rows);
            if sum > u64::from(limits.rows) {
                return Err(Error::TooManyRows);
            }
        }
    }
    if sum != u64::from(h.rows) {
        return Err(Error::BadTotal);
    }
    Ok(())
}

fn kind_rules(s: &Step<'_>) -> Result<(), Error> {
    let h = s.header;
    match h.kind {
        Kind::State | Kind::Idle | Kind::Stop => {
            if h.rows != 0 {
                return Err(Error::RowsOffRound);
            }
        }
        Kind::Round | Kind::Family => {}
    }
    if matches!(h.kind, Kind::Idle | Kind::Stop) && h.sections != 0 {
        return Err(Error::SectionsOffRound);
    }
    // a keep-alive runs no rows
    if h.kind == Kind::Round && h.streams == 0 && h.mode != Mode::Window {
        return Err(Error::BadMode);
    }
    Ok(())
}

fn section_rules(s: &Step<'_>) -> Result<(), Error> {
    let h = s.header;
    if let Some(x) = s.get(Id::Tokens)
        && x.count < h.rows
    {
        return Err(Error::BadTokens);
    }
    if let Some(x) = s.get(Id::Cuts) {
        for i in 0..x.count as usize {
            let c = x.word(i);
            if c == 0 || c >= h.rows || (i > 0 && c <= x.word(i - 1)) {
                return Err(Error::BadCut);
            }
        }
    }
    if let Some(x) = s.get(Id::Sampling) {
        use step_section::Has;
        for i in 0..x.count as usize {
            let g = x.sampling(i);
            if g.has.0 & !(Has::SEED | Has::POS0) != 0 {
                return Err(Error::BadReserved);
            }
            if (!g.has.seed() && g.seed != 0) || (!g.has.pos0() && g.pos0 != 0) {
                return Err(Error::BadSampling);
            }
            if step_section::get32(x.body, step_section::SAMPLING_SIZE * i + 60) != 0 {
                return Err(Error::BadReserved);
            }
        }
    }
    if let Some(x) = s.get(Id::Pages) {
        for v in x.patches() {
            if v.kept > v.n {
                return Err(Error::BadPages);
            }
        }
    }
    if let Some(x) = s.get(Id::Snapshots) {
        for i in 0..x.count as usize {
            let e = &x.body[step_section::SNAPSHOT_SIZE * i..][..step_section::SNAPSHOT_SIZE];
            let op = step_section::SnapOp::try_of(e[0]).ok_or(Error::BadSnapshotOp)?;
            if op == step_section::SnapOp::Drop && step_section::get32(e, 4) != 0 {
                return Err(Error::BadSnapshot);
            }
            if e[1] != 0 || e[2] != 0 || e[3] != 0 || step_section::get32(e, 20) != 0 {
                return Err(Error::BadReserved);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOMY: Limits = Limits { bytes: 1 << 20, streams: 1 << 10, rows: u32::MAX, context: u32::MAX };
    const FIX: Limits = Limits { bytes: 512, streams: 4, rows: 8, context: 64 };

    fn head(kind: Kind) -> Header {
        Header { kind, round: 3, group: 0x0A0B_0C0D, ..Header::default() }
    }

    /// Mirrors `message_test.zig:20`: the keep-alive is the header alone, and
    /// the ring's round reads back entry for entry.
    #[test]
    fn the_keep_alive_is_the_header_alone_and_a_round_reads_back() {
        let mut buf = [0u8; 256];
        let ka = encode(
            &Message { header: Header { kind: Kind::Round, round: 9, ..Header::default() }, ..Message::default() },
            FIX,
            &mut buf,
        )
        .unwrap();
        assert_eq!(ka.len(), step_header::SIZE);
        assert!(decode(ka, FIX).unwrap().keep_alive());
        let streams = [
            step_section::Stream { id: 3, op: step_section::Op::Open, first: 0, rows: 4, ..Default::default() },
            step_section::Stream { id: 7, op: step_section::Op::Continue, first: 10, rows: 1, accepted: 2, generation: 1, ..Default::default() },
            step_section::Stream { id: 9, op: step_section::Op::Resume, first: 32, rows: 2, resume_at: 32, generation: 2, ..Default::default() },
            step_section::Stream { id: 12, op: step_section::Op::Close, first: 20, rows: 0, generation: 1, ..Default::default() },
        ];
        let cuts = [4u32];
        let mut buf2 = [0u8; 256];
        let p = encode(
            &Message { header: head(Kind::Round), streams: &streams, cuts: &cuts, ..Message::default() },
            FIX,
            &mut buf2,
        )
        .unwrap();
        let s = decode(p, FIX).unwrap();
        assert!(!s.keep_alive());
        assert_eq!(s.header.rows, 7);
        assert_eq!(s.header.streams, 4);
        let map = s.row_map().unwrap();
        for (i, want) in streams.iter().enumerate() {
            assert_eq!(map.stream(i), *want);
        }
        assert_eq!(s.get(Id::Cuts).unwrap().word(0), 4);
        // the design's 64 + 8 + 28n, a cut and its padding
        assert_eq!(p.len(), 64 + 8 + 4 * 28 + 8 + 8);
    }

    /// Mirrors `message_test.zig:37`: encode refuses what decode refuses.
    #[test]
    fn encode_refuses_what_decode_refuses() {
        let mut buf = [0u8; 256];
        let bad = [step_section::Stream { id: 1, op: step_section::Op::Open, first: 2, rows: 1, ..Default::default() }];
        assert_eq!(
            encode(
                &Message { header: head(Kind::Round), streams: &bad, ..Message::default() },
                FIX,
                &mut buf
            )
            .err(),
            Some(Error::BadOpen)
        );
        let streams = [step_section::Stream { id: 3, op: step_section::Op::Open, first: 0, rows: 4, ..Default::default() }];
        assert_eq!(
            encode(
                &Message { header: head(Kind::Round), streams: &streams, ..Message::default() },
                FIX,
                &mut buf[..100]
            )
            .err(),
            Some(Error::NoRoom)
        );
    }

    /// Mirrors `message_test.zig:44`: design section 2's sizes, a 39-drop
    /// header inside the 1,024-byte inline limit.
    #[test]
    fn the_design_sizes_a_39_drop_header_inside_the_inline_limit() {
        let drops: Vec<step_section::Snapshot> = (0..80)
            .map(|i| step_section::Snapshot { op: step_section::SnapOp::Drop, id: i, ..Default::default() })
            .collect();
        let m80 = Message { header: head(Kind::State), snapshots: &drops, ..Message::default() };
        assert_eq!(size(&m80).unwrap(), 1992);
        let m40 = Message { header: head(Kind::State), snapshots: &drops[..40], ..Message::default() };
        assert_eq!(size(&m40).unwrap(), 1032);
        let m39 = Message { header: head(Kind::State), snapshots: &drops[..39], ..Message::default() };
        assert!(size(&m39).unwrap() <= 1024);
    }

    /// Mirrors `message_test.zig:55`: maximum counts are refused by name, with
    /// no overflow.
    #[test]
    fn maximum_counts_are_refused_by_name() {
        let mut buf = [0u8; 256];
        let streams = [step_section::Stream { id: 3, op: step_section::Op::Open, first: 0, rows: 4, ..Default::default() }];
        let p = write(
            &Message { header: head(Kind::Round), streams: &streams, ..Message::default() },
            &mut buf,
        )
        .unwrap();
        let p = p.to_vec();
        let mut bad = p.clone();
        bad[68..72].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode(&bad, ROOMY).err(), Some(Error::BadLength));
        // a page patch whose n claims maxInt(u32) ids
        let ids = [1u32, 2];
        let q = write(
            &Message {
                header: head(Kind::State),
                pages: &[step_section::Patch { stream: 1, first: 0, kept: 0, ids: &ids }],
                ..Message::default()
            },
            &mut buf,
        )
        .unwrap()
        .to_vec();
        let mut bad = q;
        bad[72 + 8..][..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode(&bad, ROOMY).err(), Some(Error::BadLength));
        // two streams whose rows sum past u32
        let two = [
            step_section::Stream { id: 1, op: step_section::Op::Continue, first: 0, rows: u32::MAX, ..Default::default() },
            step_section::Stream { id: 2, op: step_section::Op::Continue, first: 0, rows: 2, ..Default::default() },
        ];
        assert_eq!(
            write(&Message { header: head(Kind::Round), streams: &two, ..Message::default() }, &mut buf).err(),
            Some(Error::TooLarge)
        );
        let one = [two[0], step_section::Stream { id: 2, op: step_section::Op::Continue, first: 0, rows: 0, ..Default::default() }];
        let r = write(&Message { header: head(Kind::Round), streams: &one, ..Message::default() }, &mut buf).unwrap().to_vec();
        let mut bad = r;
        bad[72 + 28 + 12..][..4].copy_from_slice(&2u32.to_le_bytes()); // the second stream's rows, planted
        assert_eq!(decode(&bad, ROOMY).err(), Some(Error::TooManyRows));
    }

    /// Mirrors `message_test.zig:11`: size is what write writes, for every good
    /// fixture.
    #[test]
    fn size_is_what_write_writes_for_every_good_fixture() {
        use crate::step_fixtures;
        for f in step_fixtures::all() {
            if f.want.is_some() {
                continue;
            }
            let mut buf = [0u8; 1024];
            let bytes = f.bytes(&mut buf).unwrap();
            let s = decode(bytes, step_fixtures::LIMITS).unwrap();
            assert_eq!(bytes.len() as u64, step_header::SIZE as u64 + s.header.bytes);
        }
    }

    /// Mirrors `message_test.zig:75`: every truncation and every byte flip of
    /// each good fixture is taken or refused, never a panic.
    #[test]
    fn every_truncation_and_byte_flip_is_taken_or_refused() {
        use crate::step_fixtures;
        for f in step_fixtures::all() {
            if f.want.is_some() {
                continue;
            }
            let mut buf = [0u8; 1024];
            let good = f.bytes(&mut buf).unwrap().to_vec();
            for n in 0..good.len() {
                let _ = decode(&good[..n], step_fixtures::LIMITS);
            }
            for i in 0..good.len() {
                for x in [0x01u8, 0x80, 0xFF] {
                    let mut flip = good.clone();
                    flip[i] ^= x;
                    let _ = decode(&flip, step_fixtures::LIMITS);
                }
            }
        }
    }
}
