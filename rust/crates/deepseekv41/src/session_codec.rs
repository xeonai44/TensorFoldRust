//! Validate a complete bounded-state image before uploading or publishing any
//! metadata.
//!
//! Port of `zig/src/families/deepseek_v41/session_codec.zig` (42 lines) and
//! its walk `session_codec_test.zig` (213 lines). The GPU session bundle
//! shrinks to the six fields `validate` reads as [`SessionView`].

pub const REPLAY_ROWS: u32 = 128;
/// The stash rows a slot needs (the prefilled part of the tail).
pub const KEEP: u64 = (REPLAY_ROWS - 1) as u64;
/// The stash ring's rows (position p at row p % ring).
pub const RING: u64 = 128;
/// An Engram tail's maximum length.
pub const MAX_NGRAM: usize = 8;
/// The "slot" blob offsets (upstream sessions_gpu.zig:291).
pub const CED_AT: usize = 16 + 4 * MAX_NGRAM;
pub const DS_AT: usize = CED_AT + 16 + 4 * RING as usize;
pub const SLOT_BYTES: usize = DS_AT + 8;

/// A bounded-state image's refusal (upstream's `error.BadBlob`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadBlob,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadBlob")
    }
}

impl std::error::Error for Error {}

/// A slot's stash bookkeeping over `ring_rows` rows (upstream
/// forward_types.zig `StashOf`, `Stash = StashOf(ring)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stash {
    pub from: u64,
    pub hi: u64,
    pub ids: [u32; RING as usize],
}

impl Default for Stash {
    fn default() -> Self {
        Stash {
            from: 0,
            hi: 0,
            ids: [0; RING as usize],
        }
    }
}

impl Stash {
    /// A segment at `start`; a gap starts the stash over there.
    pub fn extend(&mut self, start: u64, ids: &[u32]) {
        if self.hi != start {
            self.from = start;
        }
        for (i, t) in ids.iter().enumerate() {
            self.ids[((start + i as u64) % RING) as usize] = *t;
        }
        self.hi = start + ids.len() as u64;
    }

    /// The first position held.
    pub fn lo(&self) -> u64 {
        self.from.max(self.hi.saturating_sub(KEEP))
    }

    /// The replay check: the stash ends at `end` and holds `[r0, end)`.
    pub fn covers(&self, r0: u64, end: u64) -> bool {
        self.hi == end && self.lo() <= r0 && end - r0 <= KEEP
    }

    /// The ids of positions `[r0, end)` (`covers` first).
    pub fn tail(&self, r0: u64, end: u64, out: &mut [u32]) {
        for (i, o) in out[..(end - r0) as usize].iter_mut().enumerate() {
            *o = self.ids[((r0 + i as u64) % RING) as usize];
        }
    }
}

/// One blob of a bounded-state image (upstream `kv.sessions.disk.Blob`).
#[derive(Clone, Copy, Debug)]
pub struct Blob<'a> {
    pub name: &'a str,
    pub bytes: &'a [u8],
}

/// One piece slot the session declares (upstream `sessions_gpu.zig:81 Piece`).
#[derive(Clone, Copy, Debug)]
pub struct Piece<'a> {
    pub role: &'a str,
    pub len: usize,
    /// A stacked role's stride (`0` when the role is not stacked).
    pub stride: u64,
}

/// The host session fields `validate` reads.
#[derive(Clone, Copy, Debug)]
pub struct SessionView<'a> {
    pub vocab: u32,
    pub capacity: u64,
    pub replay: bool,
    pub window: u64,
    pub pieces: &'a [Piece<'a>],
}

/// The validated image metadata (upstream session_codec.zig:5 Metadata).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metadata {
    pub pos: u64,
    pub tail_len: usize,
    pub tail: [u32; MAX_NGRAM],
    pub stash: Stash,
    pub ds: u64,
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..][..8].try_into().expect("eight bytes"))
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..][..4].try_into().expect("four bytes"))
}

/// Validate a complete bounded-state image before uploading or publishing any
/// metadata.
///
/// Upstream: `session_codec.zig:6  pub fn validate`.
///
/// # Errors
/// [`Error::BadBlob`] for any malformed, duplicated, out-of-range or
/// outside-replay field.
pub fn validate(s: &SessionView<'_>, bs: &[Blob<'_>]) -> Result<Metadata, Error> {
    if bs.len() != s.pieces.len() + 1 {
        return Err(Error::BadBlob);
    }
    let mut slot: Option<&[u8]> = None;
    for (i, b) in bs.iter().enumerate() {
        for prior in &bs[..i] {
            if b.name == prior.name {
                return Err(Error::BadBlob);
            }
        }
        if b.name == "slot" {
            slot = Some(b.bytes);
            continue;
        }
        let pc = s
            .pieces
            .iter()
            .find(|p| p.role == b.name)
            .ok_or(Error::BadBlob)?;
        if pc.len != b.bytes.len() {
            return Err(Error::BadBlob);
        }
    }
    let bytes = slot.ok_or(Error::BadBlob)?;
    if bytes.len() != SLOT_BYTES {
        return Err(Error::BadBlob);
    }
    let pos = read_u64(bytes, 0);
    let tail_len = read_u64(bytes, 8);
    if pos > s.capacity || tail_len >= MAX_NGRAM as u64 || tail_len > pos {
        return Err(Error::BadBlob);
    }
    let mut m = Metadata {
        pos,
        tail_len: tail_len as usize,
        tail: [0; MAX_NGRAM],
        stash: Stash::default(),
        ds: read_u64(bytes, DS_AT),
    };
    for (i, t) in m.tail.iter_mut().enumerate() {
        *t = read_u32(bytes, 16 + 4 * i);
        if i < m.tail_len && *t >= s.vocab {
            return Err(Error::BadBlob);
        }
    }
    let c = &bytes[CED_AT..];
    m.stash.from = read_u64(c, 0);
    m.stash.hi = read_u64(c, 8);
    if m.stash.from > m.stash.hi || m.stash.hi > pos {
        return Err(Error::BadBlob);
    }
    if !s.replay && (m.stash.from != 0 || m.stash.hi != 0) {
        return Err(Error::BadBlob);
    }
    for (i, t) in m.stash.ids.iter_mut().enumerate() {
        *t = read_u32(c, 16 + 4 * i);
    }
    let mut at = m.stash.from.max(m.stash.hi.saturating_sub(KEEP));
    while at < m.stash.hi {
        if m.stash.ids[(at % RING) as usize] >= s.vocab {
            return Err(Error::BadBlob);
        }
        at += 1;
    }
    if m.ds > pos || m.ds > s.window {
        return Err(Error::BadBlob);
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: u32 = 1000;
    const CAPACITY: u64 = 1 << 24;
    const WINDOW: u64 = 128;
    const ROLE: &str = "swa_values";

    struct Image {
        slot: Vec<u8>,
        piece: Vec<u8>,
        role: &'static str,
        blob_role: &'static str,
        declared_len: usize,
    }

    impl Image {
        fn new(pos: u64, tail_len: u64, from: u64, hi: u64, ds: u64) -> Image {
            let mut slot = vec![0u8; SLOT_BYTES];
            write(&mut slot, 0, pos);
            write(&mut slot, 8, tail_len);
            for i in 0..MAX_NGRAM {
                write_id(&mut slot, 16 + 4 * i, 7);
            }
            write(&mut slot, CED_AT, from);
            write(&mut slot, CED_AT + 8, hi);
            write(&mut slot, DS_AT, ds);
            Image {
                slot,
                piece: vec![0u8; 4],
                role: ROLE,
                blob_role: ROLE,
                declared_len: 4,
            }
        }

        fn write_id_at(&mut self, off: usize, v: u32) {
            write_id(&mut self.slot, off, v);
        }

        fn validate(&self, replay: bool, ds_rings: bool) -> Result<Metadata, Error> {
            let _ = ds_rings;
            let pieces = [Piece {
                role: self.role,
                len: self.declared_len,
                stride: 0,
            }];
            let view = SessionView {
                vocab: VOCAB,
                capacity: CAPACITY,
                replay,
                window: WINDOW,
                pieces: &pieces,
            };
            let blobs = [
                Blob {
                    name: "slot",
                    bytes: &self.slot,
                },
                Blob {
                    name: self.blob_role,
                    bytes: &self.piece,
                },
            ];
            validate(&view, &blobs)
        }
    }

    fn write(bytes: &mut [u8], off: usize, v: u64) {
        bytes[off..][..8].copy_from_slice(&v.to_le_bytes());
    }

    fn write_id(bytes: &mut [u8], off: usize, v: u32) {
        bytes[off..][..4].copy_from_slice(&v.to_le_bytes());
    }

    fn id_off(i: usize) -> usize {
        CED_AT + 16 + 4 * i
    }

    /// Upstream: `session_codec_test.zig:99`.
    #[test]
    fn session_codec_a_replay_stash_spanning_far_more_than_the_ring_is_a_valid_image() {
        let im = Image::new(59776, 3, 0, 59776, 128);
        let m = im.validate(true, false).unwrap();
        assert_eq!(59776, m.pos);
        assert_eq!(0, m.stash.from);
        assert_eq!(59776, m.stash.hi);
        assert_eq!(128, m.ds);
    }

    /// Upstream: `session_codec_test.zig:111`.
    #[test]
    fn session_codec_a_parked_drafter_offset_without_drafter_rings_is_a_valid_image() {
        let im = Image::new(9000, 3, 0, 9000, WINDOW);
        let m = im.validate(true, false).unwrap();
        assert_eq!(WINDOW, m.ds);
    }

    /// Upstream: `session_codec_test.zig:121`.
    #[test]
    fn session_codec_an_out_of_vocabulary_id_inside_the_kept_window_still_fails() {
        let mut im = Image::new(59776, 3, 0, 59776, 128);
        im.write_id_at(id_off(((59776 - 1) % RING) as usize), VOCAB);
        assert_eq!(im.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:130`.
    #[test]
    fn session_codec_an_id_below_the_held_window_is_not_validated() {
        let mut im = Image::new(59776, 3, 0, 59776, 128);
        let below = ((59776 - KEEP - 1) % RING) as usize;
        im.write_id_at(id_off(below), 0xFFFF_FFFF);
        let m = im.validate(true, false).unwrap();
        assert_eq!(59776, m.stash.hi);
    }

    /// Upstream: `session_codec_test.zig:140`.
    #[test]
    fn session_codec_a_blob_count_that_is_not_pieces_plus_1_fails() {
        let im = Image::new(9000, 3, 0, 9000, 0);
        let pieces = [Piece {
            role: ROLE,
            len: 4,
            stride: 0,
        }];
        let view = SessionView {
            vocab: VOCAB,
            capacity: CAPACITY,
            replay: true,
            window: WINDOW,
            pieces: &pieces,
        };
        let blobs = [
            Blob {
                name: "slot",
                bytes: &im.slot,
            },
            Blob {
                name: ROLE,
                bytes: &im.piece,
            },
        ];
        assert_eq!(validate(&view, &blobs[0..1]), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:147`.
    #[test]
    fn session_codec_a_role_the_pieces_do_not_declare_fails() {
        let mut im = Image::new(9000, 3, 0, 9000, 0);
        im.blob_role = "not_a_role";
        assert_eq!(im.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:155`.
    #[test]
    fn session_codec_a_piece_of_the_wrong_length_fails() {
        let mut im = Image::new(9000, 3, 0, 9000, 0);
        im.piece = vec![0u8; 3];
        assert_eq!(im.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:165`.
    #[test]
    fn session_codec_a_slot_of_the_wrong_size_fails() {
        let mut im = Image::new(9000, 3, 0, 9000, 0);
        im.slot.truncate(SLOT_BYTES - 1);
        assert_eq!(im.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:175`.
    #[test]
    fn session_codec_a_position_past_the_pools_capacity_fails() {
        let im = Image::new(CAPACITY + 1, 3, 0, CAPACITY + 1, 0);
        assert_eq!(im.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:182`.
    #[test]
    fn session_codec_from_ahead_of_hi_and_hi_ahead_of_pos_both_fail() {
        let a = Image::new(9000, 3, 9001, 9000, 0);
        let b = Image::new(9000, 3, 0, 9001, 0);
        assert_eq!(a.validate(true, false), Err(Error::BadBlob));
        assert_eq!(b.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:192`.
    #[test]
    fn session_codec_a_tail_id_past_the_vocabulary_fails() {
        let mut im = Image::new(9000, 3, 0, 9000, 0);
        im.write_id_at(16, VOCAB);
        assert_eq!(im.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:200`.
    #[test]
    fn session_codec_a_drafter_offset_past_the_window_fails() {
        let im = Image::new(9000, 3, 0, 9000, WINDOW + 1);
        assert_eq!(im.validate(true, false), Err(Error::BadBlob));
    }

    /// Upstream: `session_codec_test.zig:208`.
    #[test]
    fn session_codec_a_stash_outside_replay_still_fails() {
        let im = Image::new(9000, 3, 0, 9000, 0);
        assert_eq!(im.validate(false, true), Err(Error::BadBlob));
    }
}
