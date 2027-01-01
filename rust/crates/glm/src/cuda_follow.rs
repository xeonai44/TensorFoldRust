//! GLM's rank-0 command wire: the step `Kind` codes, the 64-byte `Header`
//! fields, the `Words` kernel argument, the flag predicates and the image
//! span serializer.
//!
//! Port of the host wire portion of `zig/src/families/glm/cuda_follow.zig`
//! (575 lines): `Kind` (`:9`), `Header` (`:12`), `Words`/`put_ids` (`:30`),
//! `promptRows` (`:371`), `indexSplit` (`:377`), `structuredStep` (`:383`)
//! and `spanWords` (`:497`). The NCCL `Link`, `Leader` and `follow` engine
//! loop need a CUDA device and a live communicator and are not part of this
//! host slice.
//!
//! Labelled adaptations:
//! - `Header` is a plain host record with an explicit little-endian 64-byte
//!   codec (`to_bytes`/`from_bytes`) instead of `std.mem.asBytes` and
//!   `bytesAsValue` over a device-downloaded buffer; no `unsafe`.
//! - The flag predicates read `Kind::from_u32` and return `false` for an
//!   unknown kind code where upstream `@fromBackingInt` traps.
//! - `span_words` uses [`Span`] (upstream `cuda_images.Span`; the CUDA image
//!   tower is unported) and refuses a short `max_words` with
//!   `FollowError::TooManyIds`.

/// A command kind on the rank-0 wire.
///
/// Upstream: `cuda_follow.zig:9  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Begin = 1,
    Prefill = 2,
    Verify = 3,
    Keep = 4,
    Draft = 5,
    End = 6,
    Drop = 7,
    Release = 8,
    Chunk = 9,
    Shared = 10,
    Image = 11,
    Block = 12,
    Many = 13,
    Redraw = 14,
    Idle = 15,
    Snapshots = 16,
    Pool = 17,
    Form = 18,
    Cuts = 19,
    Disk = 20,
}

impl Kind {
    /// Upstream: `std.enums.fromInt(Kind, k)`.
    #[must_use]
    pub fn from_u32(k: u32) -> Option<Kind> {
        match k {
            1 => Some(Kind::Begin),
            2 => Some(Kind::Prefill),
            3 => Some(Kind::Verify),
            4 => Some(Kind::Keep),
            5 => Some(Kind::Draft),
            6 => Some(Kind::End),
            7 => Some(Kind::Drop),
            8 => Some(Kind::Release),
            9 => Some(Kind::Chunk),
            10 => Some(Kind::Shared),
            11 => Some(Kind::Image),
            12 => Some(Kind::Block),
            13 => Some(Kind::Many),
            14 => Some(Kind::Redraw),
            15 => Some(Kind::Idle),
            16 => Some(Kind::Snapshots),
            17 => Some(Kind::Pool),
            18 => Some(Kind::Form),
            19 => Some(Kind::Cuts),
            20 => Some(Kind::Disk),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

/// One step as it crosses: 64 bytes, then `n` u32 ids.
///
/// Upstream: `cuda_follow.zig:12  pub const Header`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Header {
    pub kind: u32,
    /// ids that follow
    pub n: u32,
    /// draft: drafts to chain; chunk: where it starts; shared: its parts
    pub depth: u32,
    /// begin: sampled; draft: from the prompt (1), chances (2); prefill, chunk:
    /// prompt_logprobs (1); chunk: indexer rows split (2), a capped step's rows
    /// (from bit 2); verify, shared: whole rows; snapshots: pages shared
    pub flags: u32,
    /// begin: the prompt cache's pages first in its table; keep: rows; prefill,
    /// chunk: the kept state it resumes (0: none); redraw: the prompt's length;
    /// form: a bit a window's rows
    pub a: u64,
    /// begin: the sampling seed; prefill, chunk: the kept state's position
    pub seed: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub min_p: f64,
    /// begin: top_k; chunk: the prompt's length
    pub top_k: u32,
    /// the stream's sequence the step runs on (Engine.bind)
    pub slot: u32,
}

impl Header {
    /// Bytes of the header on the wire.
    pub const BYTES: usize = 64;
    /// Header words in a `Words`.
    pub const WORDS: usize = 16;

    /// The wire image: every field in declaration order, little-endian.
    ///
    /// Upstream: `std.mem.asBytes(&h)` in `send` (`:128`) and
    /// `test "a step's header is 64 bytes and keeps its fields"` (`:487`).
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..4].copy_from_slice(&self.kind.to_le_bytes());
        out[4..8].copy_from_slice(&self.n.to_le_bytes());
        out[8..12].copy_from_slice(&self.depth.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.a.to_le_bytes());
        out[24..32].copy_from_slice(&self.seed.to_le_bytes());
        out[32..40].copy_from_slice(&self.temperature.to_le_bytes());
        out[40..48].copy_from_slice(&self.top_p.to_le_bytes());
        out[48..56].copy_from_slice(&self.min_p.to_le_bytes());
        out[56..60].copy_from_slice(&self.top_k.to_le_bytes());
        out[60..64].copy_from_slice(&self.slot.to_le_bytes());
        out
    }

    /// Read a header from at least its 64 wire bytes.
    ///
    /// # Errors
    /// [`FollowError::ShortHeader`] when fewer than 64 bytes are given.
    pub fn from_bytes(bytes: &[u8]) -> Result<Header, FollowError> {
        if bytes.len() < Self::BYTES {
            return Err(FollowError::ShortHeader);
        }
        let u32_at = |at: usize| -> u32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[at..at + 4]);
            u32::from_le_bytes(b)
        };
        let u64_at = |at: usize| -> u64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[at..at + 8]);
            u64::from_le_bytes(b)
        };
        let f64_at = |at: usize| -> f64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[at..at + 8]);
            f64::from_le_bytes(b)
        };
        Ok(Header {
            kind: u32_at(0),
            n: u32_at(4),
            depth: u32_at(8),
            flags: u32_at(12),
            a: u64_at(16),
            seed: u64_at(24),
            temperature: f64_at(32),
            top_p: f64_at(40),
            min_p: f64_at(48),
            top_k: u32_at(56),
            slot: u32_at(60),
        })
    }
}

/// `tf_glm_put_words`' argument: a step's header (16 words) and up to
/// `put_ids` ids.
///
/// Upstream: `cuda_follow.zig:30  pub const Words`.
pub const WORDS: usize = 96;
/// Ids the first broadcast of a step carries beside its header: a window's,
/// or a block's reqs, in one message.
pub const INLINE_IDS: usize = 48;
/// Bytes of the first broadcast (header plus `inline_ids`).
pub const FIRST_BYTES: usize = 64 + INLINE_IDS * 4;
/// The most ids a `Words` kernel argument carries beside its header.
///
/// Upstream: `cuda_follow.zig:31  pub const put_ids = 96 - 16`.
pub const PUT_IDS: usize = WORDS - Header::WORDS;

/// Upstream: `cuda_follow.zig:30  pub const Words`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Words {
    pub w: [u32; WORDS],
}

/// Pack a step's header and ids into a `Words` argument for `tf_glm_put_words`.
///
/// Upstream: `Link.send`'s unwaited path (`cuda_follow.zig:128`–`:136`).
///
/// # Errors
/// [`FollowError::TooManyIds`] when `ids.len()` exceeds [`PUT_IDS`].
pub fn words_for(header: &Header, ids: &[u32]) -> Result<Words, FollowError> {
    if ids.len() > PUT_IDS {
        return Err(FollowError::TooManyIds);
    }
    let bytes = header.to_bytes();
    let mut w = [0u32; WORDS];
    for (i, word) in w.iter_mut().take(Header::WORDS).enumerate() {
        let mut b = [0u8; 4];
        b.copy_from_slice(&bytes[i * 4..i * 4 + 4]);
        *word = u32::from_le_bytes(b);
    }
    w[Header::WORDS..Header::WORDS + ids.len()].copy_from_slice(ids);
    Ok(Words { w })
}

/// Why a wire helper refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowError {
    TooManyIds,
    ShortHeader,
}

impl std::fmt::Display for FollowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FollowError::TooManyIds => "TooManyIds",
            FollowError::ShortHeader => "ShortHeader",
        })
    }
}

impl std::error::Error for FollowError {}

/// A prompt step whose rows go through the head: this rank's columns join
/// each pass's broadcasts.
///
/// Upstream: `cuda_follow.zig:371  fn promptRows`.
#[must_use]
pub fn prompt_rows(h: &Header) -> bool {
    matches!(Kind::from_u32(h.kind), Some(Kind::Prefill | Kind::Chunk)) && h.flags & 1 != 0
}

/// A prompt chunk whose indexer rows split across the ranks: this rank picks
/// for its block of rows.
///
/// Upstream: `cuda_follow.zig:377  fn indexSplit`.
#[must_use]
pub fn index_split(h: &Header) -> bool {
    matches!(Kind::from_u32(h.kind), Some(Kind::Chunk)) && h.flags & 2 != 0
}

/// A verify step under a grammar: this rank's columns join the gather of each
/// draw's whole rows.
///
/// Upstream: `cuda_follow.zig:383  fn structuredStep`.
#[must_use]
pub fn structured_step(h: &Header) -> bool {
    matches!(Kind::from_u32(h.kind), Some(Kind::Verify | Kind::Shared)) && h.flags & 1 != 0
}

/// Prompt rows `[at, at + n)` take image rows `[row, row + n)`.
///
/// Upstream: `cuda_images.zig:14  pub const Span` (the CUDA image tower is an
/// unported device module).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub n: u32,
    pub row: u32,
}

/// The production image-step serializer: three words a span.
///
/// Upstream: `cuda_follow.zig:497  pub fn spanWords`.
///
/// # Errors
/// [`FollowError::TooManyIds`] when `spans.len() * 3` exceeds `max_words` or
/// overflows `usize`.
pub fn span_words(spans: &[Span], max_words: usize) -> Result<Vec<u32>, FollowError> {
    let n = spans.len().checked_mul(3).ok_or(FollowError::TooManyIds)?;
    if n > max_words {
        return Err(FollowError::TooManyIds);
    }
    let mut words = Vec::with_capacity(n);
    for sp in spans {
        words.extend_from_slice(&[sp.at, sp.n, sp.row]);
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrored: `cuda_follow.zig:487` `test "a step's header is 64 bytes and keeps its fields"`.
    #[test]
    fn a_steps_header_is_64_bytes_and_keeps_its_fields() {
        let h = Header {
            kind: Kind::Draft.as_u32(),
            n: 3,
            depth: 2,
            flags: 1,
            a: 7,
            seed: 1 << 62,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            ..Header::default()
        };
        let bytes = h.to_bytes();
        assert_eq!(bytes.len(), Header::BYTES);
        let back = Header::from_bytes(&bytes).unwrap();
        assert_eq!(h, back);
        assert_eq!(Kind::from_u32(back.kind), Some(Kind::Draft));
        // Little-endian field offsets pinned on the wire image.
        assert_eq!(&bytes[0..4], &5u32.to_le_bytes());
        assert_eq!(&bytes[24..32], &(1u64 << 62).to_le_bytes());
        assert_eq!(&bytes[60..64], &0u32.to_le_bytes());
    }

    /// Mirrored (partial): `cuda_follow.zig:504` `test "128 video pairs cross
    /// the span serializer and a follower's receiver; one word short is
    /// refused"` — the span serializer half; the `Images.take` receiver is a
    /// CUDA device gap.
    #[test]
    fn video_pairs_cross_the_span_serializer_and_one_word_short_is_refused() {
        let spans: Vec<Span> = (0..128u32)
            .map(|i| Span {
                at: i * 2,
                n: 1,
                row: i,
            })
            .collect();
        let words = span_words(&spans, 3 * spans.len()).unwrap();
        assert_eq!(words.len(), 384);
        for (i, sp) in spans.iter().enumerate() {
            assert_eq!(&words[3 * i..3 * i + 3], &[sp.at, sp.n, sp.row]);
        }
        assert_eq!(
            span_words(&spans, 3 * spans.len() - 1),
            Err(FollowError::TooManyIds)
        );
    }

    /// Mirrored: `cuda_follow.zig:553` `test "flag 1 asks for prompt rows on
    /// prefill and chunk steps only (begin's is sampling, draft's from the
    /// prompt)"`.
    #[test]
    fn flag_1_asks_for_prompt_rows_on_prefill_and_chunk_steps_only() {
        assert!(prompt_rows(&Header {
            kind: Kind::Chunk.as_u32(),
            flags: 1,
            depth: 2048,
            top_k: 4000,
            ..Header::default()
        }));
        assert!(prompt_rows(&Header {
            kind: Kind::Prefill.as_u32(),
            flags: 1,
            ..Header::default()
        }));
        assert!(!prompt_rows(&Header {
            kind: Kind::Chunk.as_u32(),
            depth: 2048,
            top_k: 4000,
            ..Header::default()
        }));
        assert!(!prompt_rows(&Header {
            kind: Kind::Begin.as_u32(),
            flags: 1,
            seed: 7,
            ..Header::default()
        }));
        assert!(!prompt_rows(&Header {
            kind: Kind::Draft.as_u32(),
            flags: 1,
            depth: 3,
            ..Header::default()
        }));
    }

    /// Mirrored: `cuda_follow.zig:561` `test "flag 1 on verify and shared steps
    /// draws from whole rows; a prompt step's flag 1 does not"`.
    #[test]
    fn flag_1_on_verify_and_shared_steps_draws_from_whole_rows() {
        assert!(structured_step(&Header {
            kind: Kind::Verify.as_u32(),
            flags: 1,
            n: 4,
            ..Header::default()
        }));
        assert!(structured_step(&Header {
            kind: Kind::Shared.as_u32(),
            flags: 1,
            depth: 2,
            ..Header::default()
        }));
        assert!(!structured_step(&Header {
            kind: Kind::Verify.as_u32(),
            n: 4,
            ..Header::default()
        }));
        assert!(!structured_step(&Header {
            kind: Kind::Chunk.as_u32(),
            flags: 1,
            depth: 2048,
            ..Header::default()
        }));
        assert!(!structured_step(&Header {
            kind: Kind::Begin.as_u32(),
            flags: 1,
            ..Header::default()
        }));
    }

    /// Mirrored: `cuda_follow.zig:569` `test "flag 2 on a chunk splits its
    /// indexer rows across the ranks, beside flag 1's prompt rows; elsewhere it
    /// does not"`.
    #[test]
    fn flag_2_on_a_chunk_splits_its_indexer_rows_across_the_ranks() {
        let chunk = |flags: u32| Header {
            kind: Kind::Chunk.as_u32(),
            flags,
            depth: 65536,
            top_k: 70000,
            ..Header::default()
        };
        assert!(index_split(&chunk(2)));
        assert!(index_split(&chunk(3)));
        assert!(prompt_rows(&chunk(3)));
        assert!(!index_split(&chunk(1)));
        assert!(!index_split(&Header {
            kind: Kind::Prefill.as_u32(),
            flags: 2,
            ..Header::default()
        }));
    }

    /// Port-added: wire constants, kind codes, safe unknown-kind handling,
    /// short-header refusal, `words_for` packing and its 80-id bound.
    #[test]
    fn port_added_wire_constants_kind_codes_and_words_packing() {
        assert_eq!(WORDS, 96);
        assert_eq!(Header::WORDS, 16);
        assert_eq!(PUT_IDS, 80);
        assert_eq!(INLINE_IDS, 48);
        assert_eq!(FIRST_BYTES, 256);
        assert_eq!(Header::BYTES, 64);
        for k in 1..=20u32 {
            assert_eq!(Kind::from_u32(k).unwrap().as_u32(), k);
        }
        assert_eq!(Kind::from_u32(0), None);
        assert_eq!(Kind::from_u32(21), None);
        let unknown = Header {
            kind: 99,
            flags: 3,
            ..Header::default()
        };
        assert!(!prompt_rows(&unknown));
        assert!(!index_split(&unknown));
        assert!(!structured_step(&unknown));
        assert_eq!(
            Header::from_bytes(&[0u8; 63]),
            Err(FollowError::ShortHeader)
        );
        let h = Header {
            kind: Kind::Chunk.as_u32(),
            flags: 3,
            depth: 10,
            top_k: 12,
            a: 5,
            seed: 9,
            slot: 2,
            ..Header::default()
        };
        let ids: Vec<u32> = (0..PUT_IDS as u32).collect();
        let packed = words_for(&h, &ids).unwrap();
        let bytes = h.to_bytes();
        for (i, word) in packed.w.iter().take(Header::WORDS).enumerate() {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[i * 4..i * 4 + 4]);
            assert_eq!(*word, u32::from_le_bytes(b));
        }
        assert_eq!(&packed.w[Header::WORDS..], &ids[..]);
        let too_many = vec![0u32; PUT_IDS + 1];
        assert_eq!(words_for(&h, &too_many), Err(FollowError::TooManyIds));
        assert_eq!(FollowError::TooManyIds.to_string(), "TooManyIds");
        assert_eq!(FollowError::ShortHeader.to_string(), "ShortHeader");
    }
}
