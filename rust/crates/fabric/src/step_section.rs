//! A step header's optional sections: an 8-byte prefix, `count` entries,
//! zero padding to 8 bytes; each entry's layout.
//!
//! Port of `zig/src/fabric/step/section.zig` (308 lines).

/// Which section: its id is its bit in the header's `sections` mask, and
/// sections appear in ascending id (upstream section.zig:5 Id).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Id {
    Streams = 1,
    Tokens = 2,
    Cuts = 3,
    Sampling = 4,
    Pages = 5,
    Copies = 6,
    Snapshots = 7,
    Rows = 8,
    Family = 15,
}

impl Id {
    /// The id for a stored byte, None when unknown (`std.enums.fromInt` in
    /// the message's walk).
    pub fn of(code: u8) -> Option<Id> {
        match code {
            1 => Some(Id::Streams),
            2 => Some(Id::Tokens),
            3 => Some(Id::Cuts),
            4 => Some(Id::Sampling),
            5 => Some(Id::Pages),
            6 => Some(Id::Copies),
            7 => Some(Id::Snapshots),
            8 => Some(Id::Rows),
            15 => Some(Id::Family),
            _ => None,
        }
    }
}

/// The prefix: `id` u8, `version` u8, reserved u16, `count` u32.
pub const PREFIX: usize = 8;
pub const VERSION: u8 = 1;

/// Fixed entry sizes; `pages` has variable entries (16 bytes, then 4 a page
/// id) and `family` counts bytes.
pub const STREAM_SIZE: usize = 28;
pub const SAMPLING_SIZE: usize = 64;
pub const PATCH_FIXED: usize = 16;
pub const COPY_SIZE: usize = 8;
pub const SNAPSHOT_SIZE: usize = 24;
pub const ROW_SIZE: usize = 8;

/// What a step does with a stream (upstream section.zig:20 Op).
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
    /// The op for a stored byte, None when unknown (the message's admission).
    pub fn try_of(code: u8) -> Option<Op> {
        match code {
            1 => Some(Op::Open),
            2 => Some(Op::Continue),
            3 => Some(Op::Close),
            4 => Some(Op::Cancel),
            5 => Some(Op::Resume),
            _ => None,
        }
    }

    fn of(code: u8) -> Op {
        Self::try_of(code).unwrap_or(Op::Resume)
    }
}

/// One stream's part of a step (upstream section.zig:23 Stream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stream {
    pub id: u32,
    pub op: OpByte,
    /// The position of the stream's first row this step, and its rows.
    pub first: u32,
    pub rows: u32,
    /// The previous verify's accepted count.
    pub accepted: u32,
    /// For `resume`, the kept prompt state's position; 0 otherwise.
    pub resume_at: u32,
    /// The slot's state generation (0 for `open`).
    pub generation: u32,
}

/// The stream op as stored (the port's defaulted byte).
pub type OpByte = Op;

/// The sampling flags (upstream section.zig:52 Has, a packed u32).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Has(pub u32);

impl Has {
    pub const SEED: u32 = 1 << 0;
    pub const POS0: u32 = 1 << 1;

    pub fn seed(&self) -> bool {
        self.0 & Self::SEED != 0
    }
    pub fn pos0(&self) -> bool {
        self.0 & Self::POS0 != 0
    }
}

/// One sampler call that runs on every rank (upstream section.zig:38
/// Sampling).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sampling {
    pub stream: u32,
    pub top_k: u32,
    pub seed: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub min_p: f64,
    pub row0: u32,
    pub rows: u32,
    pub pos0: u64,
    pub has: Has,
}

/// A page-table patch (upstream section.zig:56 Patch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patch<'a> {
    pub stream: u32,
    pub first: u32,
    pub kept: u32,
    pub ids: &'a [u32],
}

/// Page `to` becomes a copy of page `from` (upstream section.zig:59 Copy).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Copy {
    pub from: u32,
    pub to: u32,
}

/// What a snapshot entry does (upstream section.zig:61 SnapOp).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum SnapOp {
    #[default]
    Drop = 1,
    Restore = 2,
    Save = 3,
}

impl SnapOp {
    /// The op for a stored byte, None when unknown (the message's admission).
    pub fn try_of(code: u8) -> Option<SnapOp> {
        match code {
            1 => Some(SnapOp::Drop),
            2 => Some(SnapOp::Restore),
            3 => Some(SnapOp::Save),
            _ => None,
        }
    }
}

/// A kept state (upstream section.zig:64 Snapshot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub op: SnapByte,
    pub stream: u32,
    pub id: u64,
    pub at: u32,
}

/// The snapshot op as stored.
pub type SnapByte = SnapOp;

/// A compact row-map entry (upstream section.zig:67 RowEntry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowEntry {
    pub id: u32,
    pub rows: u32,
}

pub fn put32(p: &mut [u8], at: usize, v: u32) {
    p[at..][..4].copy_from_slice(&v.to_le_bytes());
}

pub fn put64(p: &mut [u8], at: usize, v: u64) {
    p[at..][..8].copy_from_slice(&v.to_le_bytes());
}

pub fn get32(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..][..4].try_into().expect("4 bytes"))
}

pub fn get64(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..][..8].try_into().expect("8 bytes"))
}

/// `n` rounded up to a multiple of 8, or None past u64 (upstream
/// section.zig:86 padded).
pub fn padded(n: u64) -> Option<u64> {
    let up = n.checked_add(7)?;
    Some(up & !7u64)
}

pub fn put_prefix(p: &mut [u8], id: Id, count: u32) {
    p[0] = id as u8;
    p[1] = VERSION;
    p[2] = 0;
    p[3] = 0;
    put32(p, 4, count);
}

pub fn put_stream(p: &mut [u8], s: Stream) {
    p[..STREAM_SIZE].fill(0);
    put32(p, 0, s.id);
    p[4] = s.op as u8;
    put32(p, 8, s.first);
    put32(p, 12, s.rows);
    put32(p, 16, s.accepted);
    put32(p, 20, s.resume_at);
    put32(p, 24, s.generation);
}

/// A stream entry whose op byte the decoder has checked.
pub fn get_stream(p: &[u8]) -> Stream {
    Stream {
        id: get32(p, 0),
        op: Op::of(p[4]),
        first: get32(p, 8),
        rows: get32(p, 12),
        accepted: get32(p, 16),
        resume_at: get32(p, 20),
        generation: get32(p, 24),
    }
}

pub fn put_sampling(p: &mut [u8], s: Sampling) {
    p[..SAMPLING_SIZE].fill(0);
    put32(p, 0, s.stream);
    put32(p, 4, s.top_k);
    put64(p, 8, s.seed);
    put64(p, 16, s.temperature.to_bits());
    put64(p, 24, s.top_p.to_bits());
    put64(p, 32, s.min_p.to_bits());
    put32(p, 40, s.row0);
    put32(p, 44, s.rows);
    put64(p, 48, s.pos0);
    put32(p, 56, s.has.0);
}

pub fn get_sampling(p: &[u8]) -> Sampling {
    Sampling {
        stream: get32(p, 0),
        top_k: get32(p, 4),
        seed: get64(p, 8),
        temperature: f64::from_bits(get64(p, 16)),
        top_p: f64::from_bits(get64(p, 24)),
        min_p: f64::from_bits(get64(p, 32)),
        row0: get32(p, 40),
        rows: get32(p, 44),
        pos0: get64(p, 48),
        has: Has(get32(p, 56)),
    }
}

/// A patch's bytes: 16 + 4 a page id.
pub fn patch_size(n: u64) -> u64 {
    PATCH_FIXED as u64 + 4 * n
}

pub fn put_patch(p: &mut [u8], x: Patch<'_>) {
    put32(p, 0, x.stream);
    put32(p, 4, x.first);
    put32(p, 8, x.ids.len() as u32);
    put32(p, 12, x.kept);
    for (i, id) in x.ids.iter().enumerate() {
        put32(p, PATCH_FIXED + 4 * i, *id);
    }
}

/// A patch read in place (upstream section.zig:166 PatchView).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchView<'a> {
    pub stream: u32,
    pub first: u32,
    pub n: u32,
    pub kept: u32,
    pub ids: &'a [u8],
}

impl PatchView<'_> {
    pub fn id(&self, i: usize) -> u32 {
        get32(self.ids, 4 * i)
    }
}

/// The patch at the start of `p`, whose length the decoder has checked
/// (upstream section.zig:179 getPatch).
pub fn get_patch(p: &[u8]) -> PatchView<'_> {
    let n = get32(p, 8);
    PatchView {
        stream: get32(p, 0),
        first: get32(p, 4),
        n,
        kept: get32(p, 12),
        ids: &p[PATCH_FIXED..][..4 * n as usize],
    }
}

pub fn put_copy(p: &mut [u8], c: Copy) {
    put32(p, 0, c.from);
    put32(p, 4, c.to);
}

pub fn get_copy(p: &[u8]) -> Copy {
    Copy {
        from: get32(p, 0),
        to: get32(p, 4),
    }
}

pub fn put_snapshot(p: &mut [u8], s: Snapshot) {
    p[..SNAPSHOT_SIZE].fill(0);
    p[0] = s.op as u8;
    put32(p, 4, s.stream);
    put64(p, 8, s.id);
    put32(p, 16, s.at);
}

/// A snapshot entry whose op byte the decoder has checked.
pub fn get_snapshot(p: &[u8]) -> Snapshot {
    Snapshot {
        op: match p[0] {
            1 => SnapOp::Drop,
            2 => SnapOp::Restore,
            _ => SnapOp::Save,
        },
        stream: get32(p, 4),
        id: get64(p, 8),
        at: get32(p, 16),
    }
}

pub fn put_row(p: &mut [u8], r: RowEntry) {
    put32(p, 0, r.id);
    put32(p, 4, r.rows);
}

pub fn get_row(p: &[u8]) -> RowEntry {
    RowEntry {
        id: get32(p, 0),
        rows: get32(p, 4),
    }
}

/// A checked section in place: its id, its count and its body
/// (upstream section.zig:216 Section).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section<'a> {
    pub id: Id,
    pub count: u32,
    pub body: &'a [u8],
}

impl<'a> Section<'a> {
    fn at(&self, size: usize, i: usize) -> &'a [u8] {
        assert!(i < self.count as usize, "an entry in the section");
        &self.body[size * i..][..size]
    }

    pub fn stream(&self, i: usize) -> Stream {
        get_stream(self.at(STREAM_SIZE, i))
    }

    /// A u32 entry: a token id or a cut.
    pub fn word(&self, i: usize) -> u32 {
        get32(self.at(4, i), 0)
    }

    pub fn sampling(&self, i: usize) -> Sampling {
        get_sampling(self.at(SAMPLING_SIZE, i))
    }

    pub fn copy(&self, i: usize) -> Copy {
        get_copy(self.at(COPY_SIZE, i))
    }

    pub fn snapshot(&self, i: usize) -> Snapshot {
        get_snapshot(self.at(SNAPSHOT_SIZE, i))
    }

    pub fn row(&self, i: usize) -> RowEntry {
        get_row(self.at(ROW_SIZE, i))
    }

    /// The patches in order (upstream section.zig:252 patches).
    pub fn patches(&self) -> Patches<'a> {
        Patches {
            body: self.body,
            left: self.count,
        }
    }
}

/// The patch walk over a section's body (upstream section.zig:257
/// Patches).
#[derive(Clone, Copy, Debug)]
pub struct Patches<'a> {
    pub body: &'a [u8],
    pub left: u32,
}

impl<'a> Iterator for Patches<'a> {
    type Item = PatchView<'a>;

    fn next(&mut self) -> Option<PatchView<'a>> {
        if self.left == 0 {
            return None;
        }
        let v = get_patch(self.body);
        self.body = &self.body[patch_size(v.n as u64) as usize..];
        self.left -= 1;
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_type_round_trips_through_its_writer_and_its_reader() {
        // upstream section.zig:272's test
        let mut buf = [0u8; 128];
        let s = Stream {
            id: 9,
            op: Op::Resume,
            first: 32,
            rows: 2,
            accepted: 1,
            resume_at: 30,
            generation: 2,
        };
        put_stream(&mut buf, s);
        assert_eq!(get_stream(&buf), s);
        assert_eq!(&buf[5..8], &[0, 0, 0]);
        let nan: f64 = f64::from_bits(0x7FF8_0000_0000_0123);
        let g = Sampling {
            stream: 3,
            top_k: 40,
            seed: 1 << 63,
            temperature: -0.0,
            top_p: nan,
            min_p: 0.05,
            row0: 1,
            rows: 2,
            pos0: 77,
            has: Has(Has::SEED | Has::POS0),
        };
        put_sampling(&mut buf, g);
        let back = get_sampling(&buf);
        assert_eq!(g.temperature.to_bits(), back.temperature.to_bits()); // -0.0 keeps its sign
        assert_eq!(g.top_p.to_bits(), back.top_p.to_bits()); // the NaN keeps its payload
        assert_eq!(g.seed, back.seed);
        assert_eq!(g.has, back.has);
        assert_eq!(get32(&buf, 56), 3);
        let ids = [4u32, 5, 6];
        put_patch(&mut buf, Patch { stream: 1, first: 2, kept: 1, ids: &ids });
        let v = get_patch(&buf[..patch_size(3) as usize]);
        assert_eq!(v.n, 3);
        assert_eq!(v.kept, 1);
        assert_eq!(v.id(2), 6);
        put_copy(&mut buf, Copy { from: 7, to: 8 });
        assert_eq!(get_copy(&buf), Copy { from: 7, to: 8 });
        let k = Snapshot {
            op: SnapOp::Save,
            stream: 3,
            id: 0x1_0000_0002,
            at: 12,
        };
        put_snapshot(&mut buf, k);
        assert_eq!(get_snapshot(&buf), k);
        put_row(&mut buf, RowEntry { id: 5, rows: 1 });
        assert_eq!(get_row(&buf), RowEntry { id: 5, rows: 1 });
        // the section walk reads its entries and its patches in order
        let mut body = [0u8; 64];
        put_stream(&mut body, s);
        put_patch(&mut body[STREAM_SIZE..], Patch { stream: 1, first: 0, kept: 0, ids: &ids });
        let section = Section {
            id: Id::Streams,
            count: 1,
            body: &body[..STREAM_SIZE],
        };
        assert_eq!(section.stream(0), s);
        let patches_body = &body[STREAM_SIZE..];
        let mut patches = Section {
            id: Id::Pages,
            count: 1,
            body: patches_body,
        }
        .patches();
        assert_eq!(patches.next().unwrap().id(0), 4);
        assert!(patches.next().is_none());
    }

    #[test]
    fn padding_rounds_up_to_8_and_refuses_past_u64() {
        // upstream section.zig:302's test
        assert_eq!(padded(0), Some(0));
        assert_eq!(padded(1), Some(8));
        assert_eq!(padded(8), Some(8));
        assert_eq!(padded(9), Some(16));
        assert_eq!(padded(u64::MAX - 3), None);
    }
}
