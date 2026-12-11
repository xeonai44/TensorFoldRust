//! The host-metadata and byte layout shared by Hy4 kept-state copies and
//! their disk image.
//!
//! Port of `zig/src/families/hy4_flash/serve_snapshot_layout.zig` (218
//! lines). The header is written and read field by field at the offsets the
//! upstream `extern struct` lays out.

/// A key's width (serve_snapshot_layout.zig:4).
pub const KEY_WIDTH: usize = 576;
pub const INDEX_WIDTH: usize = 128;
pub const MAX_HELD: usize = 6;
pub const MAGIC: [u8; 8] = *b"HY4KEPT\x01";
pub const VERSION: u32 = 1;
pub const PROMPT_ROWS: u32 = 512;

/// The checkpoint geometry a kept image admits (serve_snapshot_layout.zig:11
/// Spec).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spec {
    pub layers: u32,
    pub sparse: u32,
    pub capacity: u32,
    pub vocab: u32,
    pub draft_width: u32,
}

/// The image header (serve_snapshot_layout.zig:19 Header).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub magic: [u8; 8],
    pub version: u32,
    /// Bit 0: the anchor pass used sparse recall lists.
    pub flags: u32,
    pub at: u32,
    pub anchor: u32,
    pub layers: u32,
    pub sparse: u32,
    pub capacity: u32,
    pub vocab: u32,
    pub draft_width: u32,
    pub nheld: u32,
    pub held: [u32; MAX_HELD],
    pub metadata_bytes: u64,
    pub image_bytes: u64,
}

/// The header's wire bytes (its `extern struct` size).
pub const HEADER_BYTES: usize = 88;

const _: () = assert!(std::mem::size_of::<Header>() == HEADER_BYTES);

fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_ne_bytes());
}
fn put_u64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_ne_bytes());
}
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes(b[off..off + 4].try_into().expect("four bytes"))
}
fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_ne_bytes(b[off..off + 8].try_into().expect("eight bytes"))
}

impl Header {
    /// The header's wire bytes in its `extern struct` order.
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut b = [0u8; HEADER_BYTES];
        b[..8].copy_from_slice(&self.magic);
        for (i, v) in [
            self.version,
            self.flags,
            self.at,
            self.anchor,
            self.layers,
            self.sparse,
            self.capacity,
            self.vocab,
            self.draft_width,
            self.nheld,
        ]
        .into_iter()
        .enumerate()
        {
            put_u32(&mut b, 8 + 4 * i, v);
        }
        for (i, v) in self.held.into_iter().enumerate() {
            put_u32(&mut b, 48 + 4 * i, v);
        }
        put_u64(&mut b, 72, self.metadata_bytes);
        put_u64(&mut b, 80, self.image_bytes);
        b
    }

    /// The header of at least its own bytes.
    pub fn decode(bytes: &[u8]) -> Option<Header> {
        if bytes.len() < HEADER_BYTES {
            return None;
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[..8]);
        let mut held = [0u32; MAX_HELD];
        for (i, v) in held.iter_mut().enumerate() {
            *v = u32_at(bytes, 48 + 4 * i);
        }
        Some(Header {
            magic,
            version: u32_at(bytes, 8),
            flags: u32_at(bytes, 12),
            at: u32_at(bytes, 16),
            anchor: u32_at(bytes, 20),
            layers: u32_at(bytes, 24),
            sparse: u32_at(bytes, 28),
            capacity: u32_at(bytes, 32),
            vocab: u32_at(bytes, 36),
            draft_width: u32_at(bytes, 40),
            nheld: u32_at(bytes, 44),
            held,
            metadata_bytes: u64_at(bytes, 72),
            image_bytes: u64_at(bytes, 80),
        })
    }
}

/// The computed section sizes (serve_snapshot_layout.zig:36 Layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub metadata: usize,
    pub image: usize,
    pub kv: usize,
    pub token: usize,
    pub group: usize,
}

/// Why a kept image or header is refused (serve_snapshot_layout.zig's error
/// set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DiskLayout,
    SnapshotSize,
    SnapshotOutOfStep,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::DiskLayout => "DiskLayout",
            Error::SnapshotSize => "SnapshotSize",
            Error::SnapshotOutOfStep => "SnapshotOutOfStep",
        })
    }
}

impl std::error::Error for Error {}

fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::SnapshotSize)
}

fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::SnapshotSize)
}

/// The image's sections for `spec` at `at` (serve_snapshot_layout.zig:52
/// layout).
///
/// # Errors
/// [`Error::DiskLayout`] for bad geometry, [`Error::SnapshotSize`] on
/// overflow.
pub fn layout(spec: Spec, at: u32) -> Result<Layout, Error> {
    if at == 0
        || at > spec.capacity
        || spec.layers == 0
        || spec.sparse > spec.layers
        || spec.vocab == 0
        || spec.draft_width == 0
        || spec.draft_width > MAX_HELD as u32 + 1
    {
        return Err(Error::DiskLayout);
    }
    let history = mul(at as usize, std::mem::size_of::<u32>())?;
    let logits = mul(spec.vocab as usize, std::mem::size_of::<u16>())?;
    let metadata = (add(add(HEADER_BYTES, history)?, logits)? + 3) & !3;
    let kv = mul(at as usize, KEY_WIDTH * std::mem::size_of::<u16>())?;
    let token = mul(at as usize, INDEX_WIDTH * std::mem::size_of::<u16>())?;
    // only complete groups; the next pass recomputes a partial one
    let group = mul(at as usize / 4, INDEX_WIDTH * std::mem::size_of::<u16>())?;
    let mut image = metadata;
    for layer in 0..spec.layers {
        image = add(image, kv)?;
        if layer < spec.sparse {
            image = add(image, token)?;
            image = add(image, group)?;
        }
    }
    Ok(Layout {
        metadata,
        image,
        kv,
        token,
        group,
    })
}

/// Write the header into `bytes`, zeroing the unheld draft slots
/// (serve_snapshot_layout.zig:73 encodeHeader).
///
/// # Errors
/// [`Error::SnapshotSize`] for a wrong buffer, [`Error::SnapshotOutOfStep`]
/// for an anchor or held count past the geometry.
pub fn encode_header(
    bytes: &mut [u8],
    spec: Spec,
    at: u32,
    anchor: u32,
    selected: bool,
    held: [u32; MAX_HELD],
    nheld: u32,
) -> Result<Layout, Error> {
    let l = layout(spec, at)?;
    if bytes.len() != l.image {
        return Err(Error::SnapshotSize);
    }
    if anchor >= PROMPT_ROWS || nheld >= spec.draft_width || nheld > MAX_HELD as u32 {
        return Err(Error::SnapshotOutOfStep);
    }
    let mut clean = [0u32; MAX_HELD];
    clean[..nheld as usize].copy_from_slice(&held[..nheld as usize]);
    let h = Header {
        magic: MAGIC,
        version: VERSION,
        flags: u32::from(selected),
        at,
        anchor,
        layers: spec.layers,
        sparse: spec.sparse,
        capacity: spec.capacity,
        vocab: spec.vocab,
        draft_width: spec.draft_width,
        nheld,
        held: clean,
        metadata_bytes: l.metadata as u64,
        image_bytes: l.image as u64,
    };
    bytes[..HEADER_BYTES].copy_from_slice(&h.encode());
    Ok(l)
}

/// Validate a header slice against the whole image's size before mutating a
/// state buffer (serve_snapshot_layout.zig:100 decodeHeaderBytes).
///
/// # Errors
/// [`Error::SnapshotSize`] for a short header or wrong total,
/// [`Error::DiskLayout`] for a foreign or stale header.
pub fn decode_header_bytes(
    header_bytes: &[u8],
    total_bytes: usize,
    spec: Spec,
    at: u32,
) -> Result<Header, Error> {
    if header_bytes.len() < HEADER_BYTES {
        return Err(Error::SnapshotSize);
    }
    let h = Header::decode(header_bytes).ok_or(Error::SnapshotSize)?;
    if h.magic != MAGIC
        || h.version != VERSION
        || h.flags & !1 != 0
        || h.at != at
        || h.anchor >= PROMPT_ROWS
        || h.layers != spec.layers
        || h.sparse != spec.sparse
        || h.capacity != spec.capacity
        || h.vocab != spec.vocab
        || h.draft_width != spec.draft_width
        || h.nheld >= spec.draft_width
        || h.nheld > MAX_HELD as u32
    {
        return Err(Error::DiskLayout);
    }
    let l = layout(spec, at)?;
    if total_bytes != l.image {
        return Err(Error::SnapshotSize);
    }
    if h.metadata_bytes != l.metadata as u64 || h.image_bytes != l.image as u64 {
        return Err(Error::DiskLayout);
    }
    if h.held[h.nheld as usize..].iter().any(|t| *t != 0) {
        return Err(Error::DiskLayout);
    }
    Ok(h)
}

/// A foreign version, geometry, position or truncated image is refused
/// before any live cache changes (serve_snapshot_layout.zig:116
/// decodeHeader).
///
/// # Errors
/// As [`decode_header_bytes`].
pub fn decode_header(bytes: &[u8], spec: Spec, at: u32) -> Result<Header, Error> {
    decode_header_bytes(bytes, bytes.len(), spec, at)
}

/// Whether the serialized history words equal `expected`
/// (serve_snapshot_layout.zig:121 historyEquals).
///
/// # Errors
/// [`Error::SnapshotSize`] for a wrong history length or short image.
pub fn history_equals(bytes: &[u8], at: u32, expected: &[u32]) -> Result<bool, Error> {
    if expected.len() != at as usize || bytes.len() < HEADER_BYTES + std::mem::size_of_val(expected)
    {
        return Err(Error::SnapshotSize);
    }
    let raw: Vec<u8> = expected.iter().flat_map(|v| v.to_ne_bytes()).collect();
    Ok(bytes[HEADER_BYTES..][..raw.len()] == raw)
}

/// Write the history and zero the rest of the metadata
/// (serve_snapshot_layout.zig:126 putHistory).
///
/// # Errors
/// [`Error::SnapshotSize`] for an empty history or one past the metadata.
pub fn put_history(bytes: &mut [u8], l: Layout, history: &[u32], vocab: u32) -> Result<(), Error> {
    let raw =
        HEADER_BYTES + std::mem::size_of_val(history) + vocab as usize * std::mem::size_of::<u16>();
    if raw > l.metadata || history.is_empty() {
        return Err(Error::SnapshotSize);
    }
    let log_begin = HEADER_BYTES + std::mem::size_of_val(history);
    for (i, v) in history.iter().enumerate() {
        bytes[HEADER_BYTES + 4 * i..][..4].copy_from_slice(&v.to_ne_bytes());
    }
    bytes[log_begin + vocab as usize * std::mem::size_of::<u16>()..l.metadata].fill(0);
    Ok(())
}

/// Read the history (serve_snapshot_layout.zig:134 getHistory).
///
/// # Errors
/// [`Error::SnapshotSize`] for a wrong length or short bytes.
pub fn get_history(bytes: &[u8], at: u32, out: &mut [u32]) -> Result<(), Error> {
    if out.len() != at as usize || bytes.len() < HEADER_BYTES + std::mem::size_of_val(out) {
        return Err(Error::SnapshotSize);
    }
    for (i, v) in out.iter_mut().enumerate() {
        *v = u32_at(bytes, HEADER_BYTES + 4 * i);
    }
    Ok(())
}

/// Write the logits after the history (serve_snapshot_layout.zig:139
/// putLogits).
///
/// # Errors
/// [`Error::SnapshotSize`] for an empty history or one past the metadata.
pub fn put_logits(
    bytes: &mut [u8],
    l: Layout,
    history_len: usize,
    logits: &[u16],
) -> Result<(), Error> {
    let begin = HEADER_BYTES + history_len * std::mem::size_of::<u32>();
    let end = begin + std::mem::size_of_val(logits);
    if history_len == 0 || end > l.metadata {
        return Err(Error::SnapshotSize);
    }
    for (i, v) in logits.iter().enumerate() {
        bytes[begin + 2 * i..][..2].copy_from_slice(&v.to_ne_bytes());
    }
    Ok(())
}

/// Read the logits after `history_len` history words
/// (serve_snapshot_layout.zig:146 getLogits).
///
/// # Errors
/// [`Error::SnapshotSize`] for an empty history or short bytes.
pub fn get_logits(bytes: &[u8], history_len: usize, out: &mut [u16]) -> Result<(), Error> {
    let begin = HEADER_BYTES + history_len * std::mem::size_of::<u32>();
    let end = begin + std::mem::size_of_val(out);
    if history_len == 0 || end > bytes.len() {
        return Err(Error::SnapshotSize);
    }
    for (i, v) in out.iter_mut().enumerate() {
        *v = u16::from_ne_bytes(bytes[begin + 2 * i..][..2].try_into().expect("two bytes"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (serve_snapshot_layout.zig:153): the layout
    /// excludes rollback-stale rows and the metadata serializes
    /// independently of the live state.
    #[test]
    fn the_layout_excludes_stale_rows_and_serializes_independent_metadata() {
        let spec = Spec {
            layers: 3,
            sparse: 2,
            capacity: 32,
            vocab: 5,
            draft_width: 6,
        };
        let at = 7u32;
        let l = layout(spec, at).unwrap();
        assert_eq!(l.kv, 7 * 576 * 2);
        assert_eq!(l.token, 7 * 128 * 2);
        // group 4..7 is partial and is rebuilt on continuation
        assert_eq!(l.group, 128 * 2);
        assert_eq!(l.image, l.metadata + 3 * l.kv + 2 * (l.token + l.group));

        let mut bytes = vec![0xa5u8; l.image];
        let held = [31u32, 32, 99, 99, 99, 99];
        encode_header(&mut bytes, spec, at, 4, true, held, 2).unwrap();
        let mut history = [4u32, 8, 15, 16, 23, 42, 108];
        let mut logits = [1u16, 2, 3, 4, 5];
        put_history(&mut bytes, l, &history, spec.vocab).unwrap();
        put_logits(&mut bytes, l, history.len(), &logits).unwrap();
        let h = decode_header(&bytes, spec, at).unwrap();
        assert_eq!(h.nheld, 2);
        assert_eq!(h.held, [31, 32, 0, 0, 0, 0]);
        assert_eq!(h.flags, 1);
        let mut got_history = [0u32; 7];
        let mut got_logits = [0u16; 5];
        get_history(&bytes, at, &mut got_history).unwrap();
        get_logits(&bytes, history.len(), &mut got_logits).unwrap();
        assert_eq!(got_history, history);
        assert_eq!(got_logits, logits);

        // a later live-state mutation cannot alias the serialized copy
        history[0] = 999;
        logits[0] = 999;
        // the live values moved, the serialized copy did not
        assert_eq!((history[0], logits[0]), (999, 999));
        let mut saved_history = [0u32; 7];
        let mut saved_logits = [0u16; 5];
        get_history(&bytes, at, &mut saved_history).unwrap();
        get_logits(&bytes, history.len(), &mut saved_logits).unwrap();
        assert_eq!(saved_history[0], 4);
        assert_eq!(saved_logits[0], 1);
    }

    /// Upstream's second walk (serve_snapshot_layout.zig:194): validation
    /// catches truncation, stale geometry and incomplete metadata.
    #[test]
    fn the_validation_catches_truncation_and_stale_geometry() {
        let spec = Spec {
            layers: 2,
            sparse: 1,
            capacity: 32,
            vocab: 5,
            draft_width: 6,
        };
        let l = layout(spec, 8).unwrap();
        let mut bytes = vec![0u8; l.image];
        encode_header(&mut bytes, spec, 8, 0, false, [0; MAX_HELD], 0).unwrap();
        let short = bytes.len() - 1;
        assert_eq!(
            decode_header(&bytes[..short], spec, 8),
            Err(Error::SnapshotSize)
        );
        bytes[0] ^= 1;
        assert_eq!(decode_header(&bytes, spec, 8), Err(Error::DiskLayout));
        bytes[0] ^= 1;
        let mut changed = spec;
        changed.capacity += 512;
        assert_eq!(decode_header(&bytes, changed, 8), Err(Error::DiskLayout));
        changed = spec;
        changed.vocab += 1;
        assert_eq!(decode_header(&bytes, changed, 8), Err(Error::DiskLayout));
        changed = spec;
        changed.draft_width -= 1;
        assert_eq!(decode_header(&bytes, changed, 8), Err(Error::DiskLayout));
        assert_eq!(decode_header(&bytes, spec, 7), Err(Error::DiskLayout));
        let mut short_history = [0u32; 8];
        assert_eq!(
            get_history(&bytes[..16], 8, &mut short_history),
            Err(Error::SnapshotSize)
        );
        assert_eq!(
            encode_header(&mut bytes, spec, 8, PROMPT_ROWS, false, [0; MAX_HELD], 0),
            Err(Error::SnapshotOutOfStep)
        );
    }
}
