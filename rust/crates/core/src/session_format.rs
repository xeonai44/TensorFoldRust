//! A session file (format 3): a header, then segments of 4 KiB-aligned
//! chunks, each with its own SHA-256.
//!
//! Port of `zig/src/sessions/format.zig` (280 lines).

use sha2::{Digest, Sha256};

/// "TFSESS02", the header's first bytes.
///
/// Upstream: `format.zig:7  pub const magic`.
pub const MAGIC: [u8; 8] = *b"TFSESS02";
/// The format this build reads and writes.
///
/// Upstream: `format.zig:8  pub const version`.
pub const VERSION: u32 = 3;

/// A segment's kind; upstream's is open (`_`), so this is the stored word with
/// the named values as constants.
///
/// Upstream: `format.zig:10  pub const SegKind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegKind(pub u32);

impl SegKind {
    pub const IDS: SegKind = SegKind(1);
    pub const POOL: SegKind = SegKind(2);
    pub const BLOB: SegKind = SegKind(3);
}

/// The padded header's record: what the file holds, a page of the model.
///
/// Upstream: `format.zig:12  pub const Head` (an extern struct; the port reads
/// and writes its fields little-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub magic: [u8; 8],
    pub version: u32,
    /// Bytes of Head + segments + digests (before the pad).
    pub head_bytes: u32,
    /// SHA-256 of those bytes with this field zero.
    pub head_sha: [u8; 32],
    pub key: [u8; 16],
    /// The entry whose files hold logical pages [0, first_page); zero: none.
    pub base: [u8; 16],
    /// What makes these bytes mean the same thing to a build (family, knobs,
    /// layout, split).
    pub compat: [u8; 16],
    pub tag: u32,
    pub kind: u32,
    pub page: u32,
    pub world: u32,
    pub rank: u32,
    pub first_page: u32,
    pub npages: u32,
    pub nseg: u32,
    pub ndigest: u32,
    pub pad: u32,
    pub pos: u64,
    pub total: u64,
    pub charge: u64,
}

impl Default for Head {
    fn default() -> Self {
        Head {
            magic: MAGIC,
            version: VERSION,
            head_bytes: 0,
            head_sha: [0; 32],
            key: [0; 16],
            base: [0; 16],
            compat: [0; 16],
            tag: 0,
            kind: 0,
            page: 0,
            world: 0,
            rank: 0,
            first_page: 0,
            npages: 0,
            nseg: 0,
            ndigest: 0,
            pad: 0,
            pos: 0,
            total: 0,
            charge: 0,
        }
    }
}

/// The header record's bytes.
pub const HEAD_BYTES: usize = 160;
/// Where the header's checksum sits.
pub const HEAD_SHA_AT: usize = 16;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

impl Head {
    /// The record in `b`'s first [`HEAD_BYTES`].
    pub fn read(b: &[u8]) -> Option<Head> {
        if b.len() < HEAD_BYTES {
            return None;
        }
        let mut h = Head::default();
        h.magic.copy_from_slice(&b[0..8]);
        h.version = u32_at(b, 8);
        h.head_bytes = u32_at(b, 12);
        h.head_sha.copy_from_slice(&b[16..48]);
        h.key.copy_from_slice(&b[48..64]);
        h.base.copy_from_slice(&b[64..80]);
        h.compat.copy_from_slice(&b[80..96]);
        h.tag = u32_at(b, 96);
        h.kind = u32_at(b, 100);
        h.page = u32_at(b, 104);
        h.world = u32_at(b, 108);
        h.rank = u32_at(b, 112);
        h.first_page = u32_at(b, 116);
        h.npages = u32_at(b, 120);
        h.nseg = u32_at(b, 124);
        h.ndigest = u32_at(b, 128);
        h.pad = u32_at(b, 132);
        h.pos = u64_at(b, 136);
        h.total = u64_at(b, 144);
        h.charge = u64_at(b, 152);
        Some(h)
    }

    /// The record's bytes into `b`'s first [`HEAD_BYTES`].
    pub fn write(&self, b: &mut [u8]) {
        b[..HEAD_BYTES].fill(0);
        b[0..8].copy_from_slice(&self.magic);
        put32(b, 8, self.version);
        put32(b, 12, self.head_bytes);
        b[16..48].copy_from_slice(&self.head_sha);
        b[48..64].copy_from_slice(&self.key);
        b[64..80].copy_from_slice(&self.base);
        b[80..96].copy_from_slice(&self.compat);
        put32(b, 96, self.tag);
        put32(b, 100, self.kind);
        put32(b, 104, self.page);
        put32(b, 108, self.world);
        put32(b, 112, self.rank);
        put32(b, 116, self.first_page);
        put32(b, 120, self.npages);
        put32(b, 124, self.nseg);
        put32(b, 128, self.ndigest);
        put32(b, 132, self.pad);
        put64(b, 136, self.pos);
        put64(b, 144, self.total);
        put64(b, 152, self.charge);
    }

    /// Whether a base entry is named.
    ///
    /// Upstream: `format.zig:36  pub fn hasBase`.
    pub fn has_base(&self) -> bool {
        self.base.iter().any(|&b| b != 0)
    }
}

/// One segment of the file: its name, kind and chunking.
///
/// Upstream: `format.zig:43  pub const Seg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub name: [u8; 40],
    pub kind: SegKind,
    /// Pool: the family's index in the layout.
    pub family: u32,
    pub nbytes: u64,
    pub offset: u64,
    /// Bytes a chunk (the last may be shorter) and file bytes a chunk (4 KiB
    /// multiple).
    pub chunk: u32,
    pub stride: u32,
    pub first_digest: u32,
    pub nchunks: u32,
}

impl Default for Seg {
    fn default() -> Self {
        Seg {
            name: [0; 40],
            kind: SegKind::default(),
            family: 0,
            nbytes: 0,
            offset: 0,
            chunk: 0,
            stride: 0,
            first_digest: 0,
            nchunks: 0,
        }
    }
}

/// One segment record's bytes.
pub const SEG_BYTES: usize = 80;

impl Seg {
    /// The name up to its first NUL.
    ///
    /// Upstream: `format.zig:59  pub fn nameOf`.
    pub fn name_of(&self) -> &[u8] {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        &self.name[..len]
    }

    /// Chunk i's data bytes and file span.
    ///
    /// Upstream: `format.zig:63  pub fn chunkAt`.
    pub fn chunk_at(&self, i: u32) -> Chunk {
        let data = u64::from(self.chunk).min(self.nbytes - u64::from(i) * u64::from(self.chunk)) as u32;
        Chunk {
            off: self.offset + u64::from(i) * u64::from(self.stride),
            data,
            span: up(u64::from(data)) as u32,
        }
    }

    fn read(b: &[u8]) -> Option<Seg> {
        if b.len() < SEG_BYTES {
            return None;
        }
        let mut name = [0u8; 40];
        name.copy_from_slice(&b[..40]);
        Some(Seg {
            name,
            kind: SegKind(u32_at(b, 40)),
            family: u32_at(b, 44),
            nbytes: u64_at(b, 48),
            offset: u64_at(b, 56),
            chunk: u32_at(b, 64),
            stride: u32_at(b, 68),
            first_digest: u32_at(b, 72),
            nchunks: u32_at(b, 76),
        })
    }

    fn write(&self, b: &mut [u8]) {
        b[..SEG_BYTES].fill(0);
        b[..40].copy_from_slice(&self.name);
        put32(b, 40, self.kind.0);
        put32(b, 44, self.family);
        put64(b, 48, self.nbytes);
        put64(b, 56, self.offset);
        put32(b, 64, self.chunk);
        put32(b, 68, self.stride);
        put32(b, 72, self.first_digest);
        put32(b, 76, self.nchunks);
    }
}

/// One chunk's place.
///
/// Upstream: `chunkAt`'s anonymous record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub off: u64,
    pub data: u32,
    pub span: u32,
}

/// A chunk digest.
pub type Digest32 = [u8; 32];

/// `n` rounded up to the 4 KiB page (lanes.zig's `up`).
fn up(n: u64) -> u64 {
    n.next_multiple_of(4096)
}

/// A segment name, NUL-padded to its 40 bytes.
///
/// Upstream: `format.zig:69  pub fn segName`.
pub fn seg_name(name: &[u8]) -> [u8; 40] {
    let mut n = [0u8; 40];
    let len = name.len().min(39);
    n[..len].copy_from_slice(&name[..len]);
    n
}

/// Why a layout was not built or read.
///
/// Upstream: `format.zig`'s inferred error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSegment,
    BadHeader,
    UnsupportedSessionVersion,
    ChecksumMismatch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSegment => "BadSegment",
            Error::BadHeader => "BadHeader",
            Error::UnsupportedSessionVersion => "UnsupportedSessionVersion",
            Error::ChecksumMismatch => "ChecksumMismatch",
        })
    }
}

impl std::error::Error for Error {}

/// A file's layout: offsets, chunks and the digest slots, before or after its
/// chunks are written.
///
/// Upstream: `format.zig:76  pub const Layout`.
#[derive(Clone, Debug)]
pub struct Layout {
    pub head: Head,
    pub segs: Vec<Seg>,
    pub digests: Vec<Digest32>,
    /// File bytes of the padded header.
    pub head_span: u64,
}

impl Layout {
    /// Places segments (each with name, kind, family, nbytes, chunk) after the
    /// header.
    ///
    /// Upstream: `format.zig:84  pub fn build`.
    ///
    /// # Errors
    /// [`Error::BadSegment`] for a zero chunk or a count past its width.
    pub fn build(mut head: Head, segs_in: &[Seg]) -> Result<Layout, Error> {
        let mut segs = segs_in.to_vec();
        let mut nd: u32 = 0;
        for s in &mut segs {
            if s.chunk == 0 {
                return Err(Error::BadSegment);
            }
            s.nchunks = u32::try_from(chunk_count(s.nbytes, s.chunk).ok_or(Error::BadSegment)?)
                .map_err(|_| Error::BadSegment)?;
            s.stride = u32::try_from(up(u64::from(s.chunk))).map_err(|_| Error::BadSegment)?;
            s.first_digest = nd;
            nd = nd.checked_add(s.nchunks).ok_or(Error::BadSegment)?;
        }
        head.nseg = u32::try_from(segs.len()).map_err(|_| Error::BadSegment)?;
        head.ndigest = nd;
        head.head_bytes = u32::try_from(
            HEAD_BYTES + segs.len() * SEG_BYTES + nd as usize * 32,
        )
        .map_err(|_| Error::BadSegment)?;
        let span = up(u64::from(head.head_bytes));
        let mut off = span;
        for s in &mut segs {
            s.offset = off;
            if s.nchunks > 0 {
                off += u64::from(s.nchunks - 1) * u64::from(s.stride)
                    + up(s.nbytes - u64::from(s.nchunks - 1) * u64::from(s.chunk));
            }
        }
        head.total = off;
        let digests = vec![[0u8; 32]; nd as usize];
        Ok(Layout { head, segs, digests, head_span: span })
    }

    /// The header's bytes with its checksum into `out` (at least `head_span`;
    /// the pad is zeroed).
    ///
    /// Upstream: `format.zig:118  pub fn encode`.
    ///
    /// # Panics
    /// When `out` is shorter than [`Layout::head_span`].
    pub fn encode(&mut self, out: &mut [u8]) {
        let span = self.head_span as usize;
        out[..span].fill(0);
        let mut h = self.head;
        h.head_sha = [0; 32];
        h.write(out);
        let sb = self.segs.len() * SEG_BYTES;
        for (i, s) in self.segs.iter().enumerate() {
            s.write(&mut out[HEAD_BYTES + i * SEG_BYTES..]);
        }
        for (i, d) in self.digests.iter().enumerate() {
            out[HEAD_BYTES + sb + i * 32..][..32].copy_from_slice(d);
        }
        let sha: [u8; 32] = Sha256::digest(&out[..h.head_bytes as usize]).into();
        out[HEAD_SHA_AT..][..32].copy_from_slice(&sha);
        self.head.head_sha = sha;
    }

    /// The header read back from bytes (at least head_bytes), every field
    /// checked; no chunk is past `max_stride`.
    ///
    /// Upstream: `format.zig:135  pub fn decode`.
    ///
    /// # Errors
    /// [`Error::BadHeader`] for a malformed header or segment,
    /// [`Error::UnsupportedSessionVersion`] for another version,
    /// [`Error::ChecksumMismatch`] when the checksum disagrees.
    pub fn decode(bytes: &[u8], max_stride: u64) -> Result<Layout, Error> {
        if bytes.len() < HEAD_BYTES {
            return Err(Error::BadHeader);
        }
        let h = Head::read(bytes).ok_or(Error::BadHeader)?;
        if h.magic != MAGIC {
            return Err(Error::BadHeader);
        }
        if h.version != VERSION {
            return Err(Error::UnsupportedSessionVersion);
        }
        let want = HEAD_BYTES as u64
            + u64::from(h.nseg) * SEG_BYTES as u64
            + u64::from(h.ndigest) * 32;
        if u64::from(h.head_bytes) != want || (bytes.len() as u64) < want {
            return Err(Error::BadHeader);
        }
        let want = want as usize;
        let mut sha = Sha256::new();
        sha.update(&bytes[..HEAD_SHA_AT]);
        sha.update([0u8; 32]);
        sha.update(&bytes[HEAD_SHA_AT + 32..want]);
        let check: [u8; 32] = sha.finalize().into();
        if check != h.head_sha {
            return Err(Error::ChecksumMismatch);
        }
        let mut segs = Vec::with_capacity(h.nseg as usize);
        for i in 0..h.nseg as usize {
            segs.push(
                Seg::read(&bytes[HEAD_BYTES + i * SEG_BYTES..]).ok_or(Error::BadHeader)?,
            );
        }
        let db = HEAD_BYTES + segs.len() * SEG_BYTES;
        let mut digests: Vec<Digest32> = Vec::with_capacity(h.ndigest as usize);
        for i in 0..h.ndigest as usize {
            let mut d = [0u8; 32];
            d.copy_from_slice(&bytes[db + i * 32..][..32]);
            digests.push(d);
        }
        for (i, s) in segs.iter().enumerate() {
            if s.kind == SegKind::BLOB {
                for old in &segs[..i] {
                    if old.kind == SegKind::BLOB && old.name_of() == s.name_of() {
                        return Err(Error::BadHeader);
                    }
                }
            }
        }
        let mut nd: u64 = 0;
        for s in &segs {
            if s.chunk == 0
                || u64::from(s.stride) != up(u64::from(s.chunk))
                || u64::from(s.first_digest) != nd
                || s.offset % 4096 != 0
            {
                return Err(Error::BadHeader);
            }
            if u64::from(s.stride) > max_stride {
                return Err(Error::BadHeader);
            }
            if u64::from(s.nchunks) != chunk_count(s.nbytes, s.chunk).ok_or(Error::BadHeader)? {
                return Err(Error::BadHeader);
            }
            if s.nchunks > 0 {
                let last = u64::from(s.nchunks - 1);
                let end = s
                    .offset
                    .checked_add(last * u64::from(s.stride) + up(s.nbytes - last * u64::from(s.chunk)))
                    .ok_or(Error::BadHeader)?;
                if end > h.total {
                    return Err(Error::BadHeader);
                }
            }
            nd += u64::from(s.nchunks);
        }
        if nd != u64::from(h.ndigest) {
            return Err(Error::BadHeader);
        }
        Ok(Layout { head: h, segs, digests, head_span: up(u64::from(h.head_bytes)) })
    }

    /// The segment of `kind` named `name`, if any.
    ///
    /// Upstream: `format.zig:171  pub fn find`.
    pub fn find(&self, kind: SegKind, name: &[u8]) -> Option<&Seg> {
        self.segs.iter().find(|s| s.kind == kind && s.name_of() == name)
    }
}

/// Chunks a segment of `nbytes` at `chunk`: `(nbytes + chunk - 1) / chunk`,
/// None when that would wrap.
fn chunk_count(nbytes: u64, chunk: u32) -> Option<u64> {
    nbytes.checked_add(u64::from(chunk) - 1).map(|n| n / u64::from(chunk))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(name: &str, kind: SegKind, nbytes: u64, chunk: u32) -> Seg {
        Seg { name: seg_name(name.as_bytes()), kind, nbytes, chunk, ..Seg::default() }
    }

    /// Mirrors `format.zig:177`: a layout encodes, decodes, and refuses a
    /// damaged header.
    #[test]
    fn a_layout_encodes_decodes_and_refuses_a_damaged_header() {
        let head = Head {
            key: [1; 16],
            compat: [2; 16],
            tag: 3,
            kind: 0,
            page: 256,
            world: 2,
            rank: 1,
            first_page: 4,
            npages: 9,
            pos: 2200,
            ..Head::default()
        };
        let mut l = Layout::build(
            head,
            &[
                seg("ids", SegKind::IDS, 4 * (2200 - 1024), 1 << 20),
                seg("comp.20", SegKind::POOL, 3 * 149_504, 2 * 149_504),
                seg("taps", SegKind::BLOB, 0, 4096),
            ],
        )
        .unwrap();
        assert_eq!(l.head.ndigest, 3); // 1 + 2 + 0 chunks
        assert_eq!(l.segs[0].offset, 4096);
        assert_eq!(l.segs[1].offset, 4096 + up(4 * 1176));
        let c1 = l.segs[1].chunk_at(1);
        assert_eq!(c1.data, 149_504);
        assert_eq!(c1.off, l.segs[1].offset + up(2 * 149_504));
        assert_eq!(l.segs[2].offset, l.head.total);
        l.head.charge = 123_456;
        l.digests[1][5] = 9;
        let mut buf = [0u8; 8192];
        l.encode(&mut buf);
        let back = Layout::decode(&buf, 1 << 20).unwrap();
        assert_eq!(back.head.total, l.head.total);
        assert_eq!(back.head.charge, 123_456);
        assert_eq!(back.digests[1][5], 9);
        assert_eq!(back.find(SegKind::POOL, b"comp.20").unwrap().name_of(), b"comp.20");
        let mut damaged = buf;
        damaged[200] ^= 0x40;
        assert_eq!(
            Layout::decode(&damaged, 1 << 20).err(),
            Some(Error::ChecksumMismatch)
        );
    }

    /// Mirrors `format.zig:207`: a file whose chunk is larger than the
    /// reader's buffer is refused.
    #[test]
    fn a_file_whose_chunk_is_larger_than_the_readers_buffer_is_refused() {
        let head = Head {
            key: [1; 16],
            compat: [2; 16],
            tag: 3,
            page: 256,
            world: 1,
            rank: 0,
            ..Head::default()
        };
        let mut l =
            Layout::build(head, &[seg("ids", SegKind::IDS, 3 << 20, 2 << 20)]).unwrap();
        let mut buf = [0u8; 8192];
        l.encode(&mut buf);
        // the header is whole and its checksum holds; only the buffer it would
        // be read into is too small
        assert_eq!(Layout::decode(&buf, 1 << 20).err(), Some(Error::BadHeader));
        assert_eq!(
            Layout::decode(&buf, (2 << 20) - 4096).err(),
            Some(Error::BadHeader)
        );
        let fits = Layout::decode(&buf, 2 << 20).unwrap();
        assert_eq!(fits.segs[0].chunk, 2 << 20);
    }

    /// One blob segment built whole, then given `nbytes` or `offset` as a file
    /// could carry them, re-hashed and decoded.
    fn decode_wrapped(nbytes: Option<u64>, offset: Option<u64>) {
        let head = Head {
            key: [1; 16],
            compat: [2; 16],
            tag: 3,
            page: 256,
            world: 1,
            rank: 0,
            pos: 1,
            ..Head::default()
        };
        let mut l = Layout::build(
            head,
            &[seg("taps", SegKind::BLOB, if nbytes.is_some() { 0 } else { 1 }, 4096)],
        )
        .unwrap();
        let mut buf = [0u8; 8192];
        l.encode(&mut buf);
        let whole = Layout::decode(&buf, 1 << 20).unwrap();
        drop(whole);
        if let Some(n) = nbytes {
            l.segs[0].nbytes = n;
        }
        if let Some(o) = offset {
            l.segs[0].offset = o;
        }
        l.encode(&mut buf);
        assert_eq!(Layout::decode(&buf, 1 << 20).err(), Some(Error::BadHeader));
    }

    /// Mirrors `format.zig:241` (the child it isolates in): a segment of 2^64-1
    /// bytes claiming no chunks is refused, not counted by a size that wraps.
    #[test]
    fn a_segment_of_max_bytes_claiming_no_chunks_is_refused() {
        decode_wrapped(Some(u64::MAX), None);
    }

    /// Mirrors `format.zig:246` (the child it isolates in): a segment whose
    /// last chunk ends past 2^64 is refused, not wrapped under the file's
    /// total.
    #[test]
    fn a_segment_whose_last_chunk_ends_past_u64_is_refused() {
        decode_wrapped(None, Some(u64::MAX - 4095));
    }

    /// Mirrors `format.zig:250`: duplicate blob names, including
    /// NUL-truncated collisions, are refused.
    #[test]
    fn duplicate_blob_names_including_nul_truncated_collisions_are_refused() {
        let head = Head {
            key: [1; 16],
            compat: [2; 16],
            tag: 3,
            page: 256,
            world: 1,
            ..Head::default()
        };
        let names = [
            ("taps", "taps"),
            (
                "123456789012345678901234567890123456789-a",
                "123456789012345678901234567890123456789-b",
            ),
        ];
        for (x, y) in names {
            let mut l = Layout::build(
                head,
                &[
                    seg(x, SegKind::BLOB, 4096, 4096),
                    seg(y, SegKind::BLOB, 8192, 4096),
                ],
            )
            .unwrap();
            let mut buf = [0u8; 8192];
            l.encode(&mut buf);
            assert_eq!(Layout::decode(&buf, 1 << 20).err(), Some(Error::BadHeader));
        }
    }

    /// Mirrors `format.zig:269`: a file of another format version is refused by
    /// name, a damaged magic as a bad header.
    #[test]
    fn another_version_is_refused_by_name_and_a_damaged_magic_as_a_bad_header() {
        let head = Head {
            key: [1; 16],
            compat: [2; 16],
            tag: 3,
            page: 256,
            world: 1,
            ..Head::default()
        };
        let mut l = Layout::build(head, &[seg("ids", SegKind::IDS, 4096, 4096)]).unwrap();
        let mut buf = [0u8; 8192];
        l.encode(&mut buf);
        put32(&mut buf, 8, 2);
        assert_eq!(
            Layout::decode(&buf, 1 << 20).err(),
            Some(Error::UnsupportedSessionVersion)
        );
        buf[0] ^= 0x40;
        assert_eq!(Layout::decode(&buf, 1 << 20).err(), Some(Error::BadHeader));
    }
}
