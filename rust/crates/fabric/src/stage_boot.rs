//! A stage's boot messages to rank 0 (its description, then ready) and
//! rank 0's checks that refuse a mismatch by name.
//!
//! Port of `zig/src/fabric/stage/boot.zig` (270 lines).

use crate::stage_payload::{self as payload, get32, get64, put32, put64, Backend, Dtype, Message, PayloadError};

/// The longest engine version text, and the most drafter tap layers a model
/// has.
pub const MOST_VERSION: usize = 64;
pub const MOST_TAPS: usize = 16;

/// The description's fixed part; its taps (4 bytes each) and then its version
/// text follow.
pub const DESCRIBE_FIXED: usize = 72;
pub const READY_SIZE: usize = 16;

/// The boot refusals (upstream boot.zig:18 DecodeError, :30 CheckError, :45
/// LayoutError, one enum each).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootError {
    Payload(PayloadError),
    BadLength,
    BadReserved,
    BadBackend,
    BadDtype,
    BadRowDtype,
    BadVersionText,
    BadTaps,
    EmptyRange,
    BadBoundary,
    BadShapes,
    BadFlags,
    NoRoom,
    OtherRank,
    OtherVersion,
    OtherBackend,
    OtherKvDtype,
    OtherRange,
    OtherWidth,
    OtherDtype,
    OtherPlanes,
    OtherDraftWidth,
    OtherShapes,
    OtherTaps,
    ShortCapacity,
    BadLayout,
    RangeGap,
    RangeOverlap,
    RangeShort,
    RangeBeyond,
}

impl std::fmt::Display for BootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BootError::Payload(e) => write!(f, "{e}"),
            other => f.write_str(match other {
                BootError::BadLength => "BadLength",
                BootError::BadReserved => "BadReserved",
                BootError::BadBackend => "BadBackend",
                BootError::BadDtype => "BadDtype",
                BootError::BadRowDtype => "BadRowDtype",
                BootError::BadVersionText => "BadVersionText",
                BootError::BadTaps => "BadTaps",
                BootError::EmptyRange => "EmptyRange",
                BootError::BadBoundary => "BadBoundary",
                BootError::BadShapes => "BadShapes",
                BootError::BadFlags => "BadFlags",
                BootError::NoRoom => "NoRoom",
                BootError::OtherRank => "OtherRank",
                BootError::OtherVersion => "OtherVersion",
                BootError::OtherBackend => "OtherBackend",
                BootError::OtherKvDtype => "OtherKvDtype",
                BootError::OtherRange => "OtherRange",
                BootError::OtherWidth => "OtherWidth",
                BootError::OtherDtype => "OtherDtype",
                BootError::OtherPlanes => "OtherPlanes",
                BootError::OtherDraftWidth => "OtherDraftWidth",
                BootError::OtherShapes => "OtherShapes",
                BootError::OtherTaps => "OtherTaps",
                BootError::ShortCapacity => "ShortCapacity",
                BootError::BadLayout => "BadLayout",
                BootError::RangeGap => "RangeGap",
                BootError::RangeOverlap => "RangeOverlap",
                BootError::RangeShort => "RangeShort",
                BootError::RangeBeyond => "RangeBeyond",
                _ => unreachable!(),
            }),
        }
    }
}

impl std::error::Error for BootError {}

impl From<PayloadError> for BootError {
    fn from(e: PayloadError) -> Self {
        BootError::Payload(e)
    }
}

/// A layer range, half-open: layers `first` up to but not including `end`
/// (upstream boot.zig:48 Range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub first: u32,
    pub end: u32,
}

/// The hidden rows crossing a stage boundary; `draft_width` 0 means no
/// drafter taps ride with them (upstream boot.zig:51 Boundary).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Boundary {
    pub hidden: u32,
    pub row_dtype: RowDtype,
    pub planes: u8,
    pub draft_width: u32,
}

/// The boundary's row dtype (defaulted for `Boundary::default`).
pub type RowDtype = Dtype;

/// The execution shapes every stage runs with (upstream boot.zig:54
/// Shapes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shapes {
    pub prompt_chunk: u32,
    pub max_rows: u32,
    pub parallel: u32,
    pub context: u32,
}

/// The engine's version, printable ASCII, 1 to 64 bytes (upstream
/// boot.zig:57 Text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Text {
    pub len: u8,
    pub bytes: [u8; MOST_VERSION],
}

impl Default for Text {
    fn default() -> Text {
        Text {
            len: 0,
            bytes: [0; MOST_VERSION],
        }
    }
}

impl Text {
    pub fn init(s: &[u8]) -> Result<Text, BootError> {
        if s.is_empty() || s.len() > MOST_VERSION {
            return Err(BootError::BadVersionText);
        }
        if s.iter().any(|c| !(0x20..=0x7e).contains(c)) {
            return Err(BootError::BadVersionText);
        }
        let mut t = Text {
            len: s.len() as u8,
            ..Text::default()
        };
        t.bytes[..s.len()].copy_from_slice(s);
        Ok(t)
    }

    pub fn slice(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

/// Drafter tap layer ids, strictly ascending, at most 16 (upstream
/// boot.zig:75 Taps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Taps {
    pub n: u8,
    pub ids: [u32; MOST_TAPS],
}

impl Taps {
    pub fn init(ids: &[u32]) -> Result<Taps, BootError> {
        if ids.len() > MOST_TAPS {
            return Err(BootError::BadTaps);
        }
        for pair in ids.windows(2) {
            if pair[1] <= pair[0] {
                return Err(BootError::BadTaps);
            }
        }
        let mut t = Taps {
            n: ids.len() as u8,
            ..Taps::default()
        };
        t.ids[..ids.len()].copy_from_slice(ids);
        Ok(t)
    }

    pub fn slice(&self) -> &[u32] {
        &self.ids[..self.n as usize]
    }
}

/// What a stage tells rank 0 at boot (upstream boot.zig:93 Description).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Description {
    pub rank: u32,
    pub world: u32,
    pub version: Text,
    pub backend: Backend,
    pub kv_dtype: Dtype,
    pub range: Range,
    pub boundary: Boundary,
    pub shapes: Shapes,
    /// The drafter tap layers inside this stage's range.
    pub taps: Taps,
    /// Capacity: the KV rows and the recurrent states this stage can hold.
    pub kv_rows: u64,
    pub states: u32,
}

impl Description {
    pub fn size(&self) -> usize {
        DESCRIBE_FIXED + 4 * self.taps.n as usize + self.version.len as usize
    }
}

/// The description's bytes at the start of `out` (upstream boot.zig:114
/// encodeDescription).
pub fn encode_description<'a>(d: &Description, out: &'a mut [u8]) -> Result<&'a mut [u8], BootError> {
    let n = d.size();
    if out.len() < n {
        return Err(BootError::NoRoom);
    }
    let p = &mut out[..n];
    p.fill(0);
    payload::put(p, Message::Describe);
    put32(p, 8, d.rank);
    put32(p, 12, d.world);
    p[16] = d.backend as u8;
    p[17] = d.kv_dtype as u8;
    p[18] = d.boundary.row_dtype as u8;
    p[19] = d.boundary.planes;
    p[20] = d.taps.n;
    p[21] = d.version.len;
    put32(p, 24, d.range.first);
    put32(p, 28, d.range.end);
    put32(p, 32, d.boundary.hidden);
    put32(p, 36, d.boundary.draft_width);
    put32(p, 40, d.shapes.prompt_chunk);
    put32(p, 44, d.shapes.max_rows);
    put32(p, 48, d.shapes.parallel);
    put32(p, 52, d.shapes.context);
    put64(p, 56, d.kv_rows);
    put32(p, 64, d.states);
    for (i, id) in d.taps.slice().iter().enumerate() {
        put32(p, DESCRIBE_FIXED + 4 * i, *id);
    }
    let at = DESCRIBE_FIXED + 4 * d.taps.n as usize;
    p[at..at + d.version.slice().len()].copy_from_slice(d.version.slice());
    Ok(p)
}

/// A description from `p`, refused by name when malformed (upstream
/// boot.zig:144 decodeDescription).
pub fn decode_description(p: &[u8]) -> Result<Description, BootError> {
    payload::expect(p, Message::Describe)?;
    if p.len() < DESCRIBE_FIXED {
        return Err(BootError::BadLength);
    }
    let n_taps: usize = p[20] as usize;
    if n_taps > MOST_TAPS {
        return Err(BootError::BadTaps);
    }
    if p.len() != DESCRIBE_FIXED + 4 * n_taps + p[21] as usize {
        return Err(BootError::BadLength);
    }
    if p[22] != 0 || p[23] != 0 || get32(p, 68) != 0 {
        return Err(BootError::BadReserved);
    }
    let row_dtype = Dtype::of(p[18]).ok_or(BootError::BadDtype)?;
    if row_dtype.bytes().is_none() {
        return Err(BootError::BadRowDtype);
    }
    let mut ids = [0u32; MOST_TAPS];
    for (i, id) in ids[..n_taps].iter_mut().enumerate() {
        *id = get32(p, DESCRIBE_FIXED + 4 * i);
    }
    let d = Description {
        rank: get32(p, 8),
        world: get32(p, 12),
        version: Text::init(&p[DESCRIBE_FIXED + 4 * n_taps..])?,
        backend: Backend::of(p[16]).ok_or(BootError::BadBackend)?,
        kv_dtype: Dtype::of(p[17]).ok_or(BootError::BadDtype)?,
        range: Range {
            first: get32(p, 24),
            end: get32(p, 28),
        },
        boundary: Boundary {
            hidden: get32(p, 32),
            row_dtype,
            planes: p[19],
            draft_width: get32(p, 36),
        },
        shapes: Shapes {
            prompt_chunk: get32(p, 40),
            max_rows: get32(p, 44),
            parallel: get32(p, 48),
            context: get32(p, 52),
        },
        taps: Taps::init(&ids[..n_taps])?,
        kv_rows: get64(p, 56),
        states: get32(p, 64),
    };
    if d.range.first >= d.range.end {
        return Err(BootError::EmptyRange);
    }
    for id in d.taps.slice() {
        if *id < d.range.first || *id >= d.range.end {
            return Err(BootError::BadTaps);
        }
    }
    if d.boundary.hidden == 0 || d.boundary.planes == 0 {
        return Err(BootError::BadBoundary);
    }
    let s = d.shapes;
    if s.prompt_chunk == 0 || s.max_rows == 0 || s.parallel == 0 || s.context == 0 {
        return Err(BootError::BadShapes);
    }
    Ok(d)
}

/// The model and engine every stage must match, as rank 0 sees them
/// (upstream boot.zig:182 Model).
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    pub version: &'a [u8],
    pub kv_dtype: Dtype,
    pub layers: u32,
    pub boundary: Boundary,
    pub shapes: Shapes,
    /// Every drafter tap layer, strictly ascending; each stage owns those
    /// inside its range.
    pub taps: &'a [u32],
}

/// Rank 0's plan for one stage (upstream boot.zig:192 Expect).
#[derive(Clone, Copy, Debug)]
pub struct Expect<'a> {
    pub model: &'a Model<'a>,
    pub rank: u32,
    pub world: u32,
    pub backend: Backend,
    pub range: Range,
}

/// A stage's description against rank 0's expectation; the first mismatch is
/// refused by its name (upstream boot.zig:196 check).
pub fn check(e: &Expect<'_>, d: &Description) -> Result<(), BootError> {
    let m = e.model;
    if d.rank != e.rank || d.world != e.world {
        return Err(BootError::OtherRank);
    }
    if d.version.slice() != m.version {
        return Err(BootError::OtherVersion);
    }
    if d.backend != e.backend {
        return Err(BootError::OtherBackend);
    }
    if d.kv_dtype != m.kv_dtype {
        return Err(BootError::OtherKvDtype);
    }
    if d.range != e.range {
        return Err(BootError::OtherRange);
    }
    if d.boundary.hidden != m.boundary.hidden {
        return Err(BootError::OtherWidth);
    }
    if d.boundary.row_dtype != m.boundary.row_dtype {
        return Err(BootError::OtherDtype);
    }
    if d.boundary.planes != m.boundary.planes {
        return Err(BootError::OtherPlanes);
    }
    if d.boundary.draft_width != m.boundary.draft_width {
        return Err(BootError::OtherDraftWidth);
    }
    if d.shapes != m.shapes {
        return Err(BootError::OtherShapes);
    }
    let mut owned: usize = 0;
    for id in m.taps {
        if *id < e.range.first || *id >= e.range.end {
            continue;
        }
        if owned >= d.taps.n as usize || d.taps.ids[owned] != *id {
            return Err(BootError::OtherTaps);
        }
        owned += 1;
    }
    if owned != d.taps.n as usize {
        return Err(BootError::OtherTaps);
    }
    if d.kv_rows < m.shapes.context as u64 || d.states < m.shapes.parallel {
        return Err(BootError::ShortCapacity);
    }
    Ok(())
}

/// A layout of `ranges` in rank order: contiguous from layer 0 to the model's
/// `layers`, none empty, none overlapping (upstream boot.zig:219
/// checkLayout).
pub fn check_layout(layers: u32, ranges: &[Range]) -> Result<(), BootError> {
    if ranges.is_empty() {
        return Err(BootError::BadLayout);
    }
    let mut at: u32 = 0;
    for r in ranges {
        if r.first >= r.end {
            return Err(BootError::EmptyRange);
        }
        if r.first > at {
            return Err(BootError::RangeGap);
        }
        if r.first < at {
            return Err(BootError::RangeOverlap);
        }
        if r.end > layers {
            return Err(BootError::RangeBeyond);
        }
        at = r.end;
    }
    if at != layers {
        return Err(BootError::RangeShort);
    }
    Ok(())
}

/// The tightest stage's capacity: rank 0's admission charges by it
/// (upstream boot.zig:233 tightest).
pub fn tightest(descs: &[Description]) -> (u64, u32) {
    let mut kv = u64::MAX;
    let mut st = u32::MAX;
    for d in descs {
        kv = kv.min(d.kv_rows);
        st = st.min(d.states);
    }
    (kv, st)
}

/// A stage's ready report (upstream boot.zig:244 Ready).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ready {
    pub rank: u32,
    pub loaded: bool,
    pub warm: bool,
}

impl Ready {
    pub fn ready(&self) -> bool {
        self.loaded && self.warm
    }
}

pub fn encode_ready(r: Ready, out: &mut [u8]) -> Result<&mut [u8], BootError> {
    if out.len() < READY_SIZE {
        return Err(BootError::NoRoom);
    }
    let p = &mut out[..READY_SIZE];
    payload::put(p, Message::Ready);
    put32(p, 8, r.rank);
    put32(
        p,
        12,
        u32::from(r.loaded) | (u32::from(r.warm) << 1),
    );
    Ok(p)
}

/// A ready report from `p`; flags other than bit 0 (loaded) and bit 1 (warm)
/// are refused (upstream boot.zig:264 decodeReady).
pub fn decode_ready(p: &[u8]) -> Result<Ready, BootError> {
    payload::expect(p, Message::Ready)?;
    if p.len() != READY_SIZE {
        return Err(BootError::BadLength);
    }
    let flags = get32(p, 12);
    if flags & !3 != 0 {
        return Err(BootError::BadFlags);
    }
    Ok(Ready {
        rank: get32(p, 8),
        loaded: flags & 1 != 0,
        warm: flags & 2 != 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn description() -> Description {
        Description {
            rank: 1,
            world: 3,
            version: Text::init(b"1.2.3").unwrap(),
            backend: Backend::Metal,
            kv_dtype: Dtype::Bf16,
            range: Range { first: 4, end: 20 },
            boundary: Boundary { hidden: 4096, row_dtype: Dtype::Bf16, planes: 2, draft_width: 8 },
            shapes: Shapes { prompt_chunk: 512, max_rows: 16, parallel: 4, context: 8192 },
            taps: Taps::init(&[6, 12]).unwrap(),
            kv_rows: 8192,
            states: 4,
        }
    }

    #[test]
    fn a_description_round_trips_and_each_malformation_is_named() {
        let mut buf = [0u8; 256];
        let d = description();
        let p = encode_description(&d, &mut buf).unwrap();
        assert_eq!(decode_description(p), Ok(d));
        // a tap outside the range
        let mut bad = description();
        bad.taps = Taps::init(&[2]).unwrap();
        let p = encode_description(&bad, &mut buf).unwrap();
        assert_eq!(decode_description(p), Err(BootError::BadTaps));
        // an empty range
        bad = description();
        bad.range = Range { first: 7, end: 7 };
        let p = encode_description(&bad, &mut buf).unwrap();
        assert_eq!(decode_description(p), Err(BootError::EmptyRange));
        // a zero boundary or shape
        bad = description();
        bad.boundary.planes = 0;
        let p = encode_description(&bad, &mut buf).unwrap();
        assert_eq!(decode_description(p), Err(BootError::BadBoundary));
        bad = description();
        bad.shapes.context = 0;
        let p = encode_description(&bad, &mut buf).unwrap();
        assert_eq!(decode_description(p), Err(BootError::BadShapes));
        // a reserved byte
        let p = encode_description(&d, &mut buf).unwrap();
        p[23] = 1;
        assert_eq!(decode_description(p), Err(BootError::BadReserved));
        // a non-packed row dtype
        let p = encode_description(&d, &mut buf).unwrap();
        p[18] = Dtype::Nvfp4 as u8;
        assert_eq!(decode_description(p), Err(BootError::BadRowDtype));
        // a bad version text
        assert_eq!(Text::init(&[0x7f]).err(), Some(BootError::BadVersionText));
        assert_eq!(Text::init(b"").err(), Some(BootError::BadVersionText));
        assert_eq!(Text::init(&[b'x'; 65]).err(), Some(BootError::BadVersionText));
        // a bad tap order
        assert_eq!(Taps::init(&[5, 5]).err(), Some(BootError::BadTaps));
        assert_eq!(Taps::init(&[6, 5]).err(), Some(BootError::BadTaps));
    }

    #[test]
    fn the_expectation_checks_each_field_in_order() {
        let taps = [6u32, 12];
        let model = Model {
            version: b"1.2.3",
            kv_dtype: Dtype::Bf16,
            layers: 32,
            boundary: Boundary { hidden: 4096, row_dtype: Dtype::Bf16, planes: 2, draft_width: 8 },
            shapes: Shapes { prompt_chunk: 512, max_rows: 16, parallel: 4, context: 8192 },
            taps: &taps,
        };
        let e = Expect {
            model: &model,
            rank: 1,
            world: 3,
            backend: Backend::Metal,
            range: Range { first: 4, end: 20 },
        };
        let d = description();
        check(&e, &d).unwrap();
        let mut bad = d;
        bad.rank = 0;
        assert_eq!(check(&e, &bad), Err(BootError::OtherRank));
        bad = d;
        bad.version = Text::init(b"9.9.9").unwrap();
        assert_eq!(check(&e, &bad), Err(BootError::OtherVersion));
        bad = d;
        bad.range.end = 19;
        assert_eq!(check(&e, &bad), Err(BootError::OtherRange));
        bad = d;
        bad.taps = Taps::init(&[6]).unwrap();
        assert_eq!(check(&e, &bad), Err(BootError::OtherTaps));
        bad = d;
        bad.kv_rows = 100;
        assert_eq!(check(&e, &bad), Err(BootError::ShortCapacity));
        bad = d;
        bad.states = 1;
        assert_eq!(check(&e, &bad), Err(BootError::ShortCapacity));
    }

    #[test]
    fn the_layout_is_contiguous_and_the_tightest_capacity_is_the_minimum() {
        let ok = [Range { first: 0, end: 8 }, Range { first: 8, end: 32 }];
        assert_eq!(check_layout(32, &ok), Ok(()));
        assert_eq!(check_layout(32, &[Range { first: 0, end: 8 }, Range { first: 9, end: 32 }]), Err(BootError::RangeGap));
        assert_eq!(check_layout(32, &[Range { first: 0, end: 9 }, Range { first: 8, end: 32 }]), Err(BootError::RangeOverlap));
        assert_eq!(check_layout(32, &[Range { first: 0, end: 7 }]), Err(BootError::RangeShort));
        assert_eq!(check_layout(32, &[Range { first: 0, end: 33 }]), Err(BootError::RangeBeyond));
        assert_eq!(check_layout(32, &[Range { first: 4, end: 4 }]), Err(BootError::EmptyRange));
        assert_eq!(check_layout(32, &[]), Err(BootError::BadLayout));
        let mut a = description();
        let mut b = description();
        a.kv_rows = 100;
        b.kv_rows = 50;
        a.states = 9;
        b.states = 3;
        assert_eq!(tightest(&[a, b]), (50, 3));
    }

    #[test]
    fn a_ready_report_round_trips_with_only_its_two_flags() {
        let mut buf = [0u8; READY_SIZE];
        let r = Ready { rank: 2, loaded: true, warm: false };
        let p = encode_ready(r, &mut buf).unwrap();
        assert_eq!(decode_ready(p), Ok(r));
        assert!(!r.ready());
        let p = encode_ready(Ready { rank: 2, loaded: true, warm: true }, &mut buf).unwrap();
        assert!(decode_ready(p).unwrap().ready());
        let p = encode_ready(r, &mut buf).unwrap();
        p[12] |= 4;
        assert_eq!(decode_ready(p), Err(BootError::BadFlags));
        assert_eq!(decode_ready(&p[..15]), Err(BootError::BadLength));
    }
}
