//! Exact DeepSeek AI `inference/engram.py` hashes; metadata from the released
//! Flash configuration.
//!
//! Port of `zig/src/families/deepseek_v41/engram_hash.zig` (156 lines).

use sha2::{Digest, Sha256};

pub const ORDER: usize = 4;
pub const HEADS: usize = 8;
pub const COLUMNS: usize = 24;
pub const DEAD: i32 = -1;
pub const RAW_VOCAB: usize = 129280;
pub const COMPRESSED_VOCAB: u32 = 99092;
pub const PAD_ID: u32 = 2;

/// One layer's hash metadata.
///
/// Upstream: `engram_hash.zig:12  pub const Layer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Layer {
    pub layer_id: u32,
    pub rows: u32,
    pub multipliers: [u64; ORDER],
    pub primes: [u32; COLUMNS],
    pub offsets: [u32; COLUMNS],
}

/// A layer's record, its offsets the running sum of its primes.
const fn layer(id: u32, rows: u32, multipliers: [u64; ORDER], primes: [u32; COLUMNS]) -> Layer {
    let mut offsets = [0u32; COLUMNS];
    let mut offset: u32 = 0;
    let mut i = 0;
    while i < primes.len() {
        offsets[i] = offset;
        offset += primes[i];
        i += 1;
    }
    assert!(offset == rows);
    Layer {
        layer_id: id,
        rows,
        multipliers,
        primes,
        offsets,
    }
}

/// The released layers.
pub const LAYERS: [Layer; 2] = [
    layer(
        1,
        384006168,
        [
            76632096046245,
            4839876093313,
            35959672319349,
            73987337458391,
        ],
        [
            16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
            16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
            16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
        ],
    ),
    layer(
        14,
        384016682,
        [
            67716810739261,
            51510806800915,
            30921347202721,
            82619226485591,
        ],
        [
            16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
            16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
            16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
        ],
    ),
];

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..][..4].try_into().expect("four bytes"))
}

/// The engram's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEngramMetadata,
    InvalidEngramTokenizer,
    InvalidEngramTokenMap,
    InvalidEngramToken,
    InvalidEngramChunk,
    InvalidEngramCompressedId,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEngramMetadata => "InvalidEngramMetadata",
            Error::InvalidEngramTokenizer => "InvalidEngramTokenizer",
            Error::InvalidEngramTokenMap => "InvalidEngramTokenMap",
            Error::InvalidEngramToken => "InvalidEngramToken",
            Error::InvalidEngramChunk => "InvalidEngramChunk",
            Error::InvalidEngramCompressedId => "InvalidEngramCompressedId",
        })
    }
}

impl std::error::Error for Error {}

/// Borrowed packed metadata; the caller owns the blob; adapters own any device
/// upload.
///
/// Upstream: `engram_hash.zig:49  pub const TokenMap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenMap<'a> {
    pub bytes: &'a [u8],
}

impl<'a> TokenMap<'a> {
    /// The map from a packed blob: magic, header fields, the tokenizer digest
    /// and every layer's metadata, then the map's own digest.
    ///
    /// Upstream: `engram_hash.zig:52  pub fn parse`.
    ///
    /// # Errors
    /// [`Error::InvalidEngramMetadata`], [`Error::InvalidEngramTokenizer`] or
    /// [`Error::InvalidEngramTokenMap`] for a blob that is not the release's.
    pub fn parse(blob: &'a [u8]) -> Result<TokenMap<'a>, Error> {
        const HEADER: usize = 96;
        const LAYER_SIZE: usize = 232;
        let map_offset = HEADER + LAYERS.len() * LAYER_SIZE;
        if blob.len() != map_offset + RAW_VOCAB * 4 || &blob[0..8] != b"DSENGR01" {
            return Err(Error::InvalidEngramMetadata);
        }
        let expected = [
            RAW_VOCAB as u32,
            COMPRESSED_VOCAB,
            PAD_ID,
            ORDER as u32,
            HEADS as u32,
            LAYERS.len() as u32,
        ];
        for (i, value) in expected.iter().enumerate() {
            if word(blob, 8 + i * 4) != *value {
                return Err(Error::InvalidEngramMetadata);
            }
        }
        // Reject a tokenizer which happened to have the right size but
        // normalized differently.
        const TOKENIZER_SHA: [u8; 32] = [
            0xc9, 0x0d, 0xfa, 0x01, 0x24, 0x9d, 0xb1, 0xbe, 0x42, 0x45, 0x78, 0x0a, 0x05, 0x2e,
            0xde, 0x75, 0x2e, 0x13, 0x61, 0xc6, 0x12, 0xac, 0x6d, 0x08, 0xe2, 0xbd, 0xad, 0xa7,
            0xd5, 0x99, 0x47, 0x6b,
        ];
        if blob[32..64] != TOKENIZER_SHA {
            return Err(Error::InvalidEngramTokenizer);
        }
        for (i, meta) in LAYERS.iter().enumerate() {
            let at = HEADER + i * LAYER_SIZE;
            if word(blob, at) != meta.layer_id || word(blob, at + 4) != meta.rows {
                return Err(Error::InvalidEngramMetadata);
            }
            for (j, v) in meta.multipliers.iter().enumerate() {
                if u64::from_le_bytes(blob[at + 8 + j * 8..][..8].try_into().expect("eight")) != *v
                {
                    return Err(Error::InvalidEngramMetadata);
                }
            }
            for (j, v) in meta.primes.iter().enumerate() {
                if word(blob, at + 40 + j * 4) != *v {
                    return Err(Error::InvalidEngramMetadata);
                }
            }
            for (j, v) in meta.offsets.iter().enumerate() {
                if word(blob, at + 136 + j * 4) != *v {
                    return Err(Error::InvalidEngramMetadata);
                }
            }
        }
        let result = TokenMap {
            bytes: &blob[map_offset..],
        };
        for id in 0..RAW_VOCAB {
            if word(result.bytes, id * 4) >= COMPRESSED_VOCAB {
                return Err(Error::InvalidEngramTokenMap);
            }
        }
        if result.get(2)? != PAD_ID {
            return Err(Error::InvalidEngramTokenMap);
        }
        const MAP_SHA: [u8; 32] = [
            0xc6, 0x0a, 0x86, 0x32, 0x2e, 0xc1, 0x7b, 0x41, 0x42, 0xbf, 0xef, 0x3c, 0x57, 0xa8,
            0xd8, 0x1f, 0xb4, 0x28, 0x55, 0x0c, 0xdf, 0x48, 0x7f, 0x88, 0xa4, 0x32, 0x0c, 0xb5,
            0x9f, 0xe4, 0x64, 0x81,
        ];
        let digest = Sha256::digest(result.bytes);
        if digest[..] != MAP_SHA {
            return Err(Error::InvalidEngramTokenMap);
        }
        Ok(result)
    }

    /// The compressed id of `token`.
    ///
    /// Upstream: `engram_hash.zig:89  pub fn get`.
    ///
    /// # Errors
    /// [`Error::InvalidEngramToken`] past the map.
    pub fn get(&self, token: u32) -> Result<u32, Error> {
        if token as usize >= self.bytes.len() / 4 {
            return Err(Error::InvalidEngramToken);
        }
        Ok(word(self.bytes, token as usize * 4))
    }
}

/// Only the previous three positions are retained, including DEAD positions;
/// newest is first.
///
/// Upstream: `engram_hash.zig:96  pub const History`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct History {
    pub tail: [i32; ORDER - 1],
    pub position: u64,
}

impl Default for History {
    fn default() -> Self {
        History {
            tail: [DEAD; ORDER - 1],
            position: 0,
        }
    }
}

impl History {
    /// Forget every position.
    ///
    /// Upstream: `engram_hash.zig:100  pub fn reset`.
    pub fn reset(&mut self) {
        *self = History::default();
    }

    /// A copy for a speculative walk.
    ///
    /// Upstream: `engram_hash.zig:104  pub fn snapshot`.
    pub fn snapshot(self) -> History {
        self
    }

    /// Restore before replaying the accepted prefix of a speculative chunk.
    ///
    /// Upstream: `engram_hash.zig:109  pub fn rollback`.
    pub fn rollback(&mut self, saved: History) {
        *self = saved;
    }

    /// One position's hashes, advancing the history.
    ///
    /// Upstream: `engram_hash.zig:113  pub fn push`.
    ///
    /// # Errors
    /// [`Error::InvalidEngramChunk`] past u64, or
    /// [`Error::InvalidEngramCompressedId`] for an id outside the compressed
    /// range.
    pub fn push(&mut self, compressed: i32, meta: Layer) -> Result<[u32; COLUMNS], Error> {
        if self.position == u64::MAX {
            return Err(Error::InvalidEngramChunk);
        }
        if compressed < DEAD || compressed >= COMPRESSED_VOCAB as i32 {
            return Err(Error::InvalidEngramCompressedId);
        }
        let mut tokens = [PAD_ID; ORDER];
        let mut blocked = compressed == DEAD;
        if !blocked {
            tokens[0] = compressed as u32;
        }
        for i in 0..ORDER - 1 {
            blocked = blocked || self.position <= i as u64 || self.tail[i] == DEAD;
            if !blocked {
                tokens[i + 1] = self.tail[i] as u32;
            }
        }
        let mut result = [0u32; COLUMNS];
        hash_values(
            &tokens,
            &meta.multipliers,
            &meta.primes,
            &meta.offsets,
            HEADS,
            &mut result,
        );
        self.tail[2] = self.tail[1];
        self.tail[1] = self.tail[0];
        self.tail[0] = compressed;
        self.position += 1;
        Ok(result)
    }
}

/// One chunk's hashes: single sequence, token mask bytes (0 = DEAD), output
/// `[tokens, 24]`, no allocations or lost chunk history.
///
/// Upstream: `engram_hash.zig:134  pub fn hashChunk`.
///
/// # Errors
/// [`Error::InvalidEngramChunk`] for mismatched lengths or a position past
/// u64, the map's errors, or an invalid compressed id.
pub fn hash_chunk(
    history: &mut History,
    map: TokenMap<'_>,
    meta: Layer,
    ids: &[u32],
    mask: Option<&[u8]>,
    out: &mut [[u32; COLUMNS]],
) -> Result<(), Error> {
    if out.len() != ids.len() || mask.is_some_and(|m| m.len() != ids.len()) {
        return Err(Error::InvalidEngramChunk);
    }
    if ids.len() as u64 > u64::MAX - history.position {
        return Err(Error::InvalidEngramChunk);
    }
    // Validate the entire chunk before mutating history.
    for &token in ids {
        let _ = map.get(token)?;
    }
    for (i, &token) in ids.iter().enumerate() {
        let compressed: i32 = if mask.is_some_and(|m| m[i] == 0) {
            DEAD
        } else {
            map.get(token)? as i32
        };
        out[i] = history.push(compressed, meta)?;
    }
    Ok(())
}

/// One hash equation for canonical history and the chain's window/lookback
/// adapter.
///
/// Upstream: `engram_hash.zig:146  pub fn hashValues`.
pub fn hash_values(
    tokens: &[u32],
    mult: &[u64],
    primes: &[u32],
    offsets: &[u32],
    head_count: usize,
    out: &mut [u32],
) {
    let mut rolling: u64 = 0;
    for (shift, &token) in tokens.iter().enumerate() {
        rolling ^= u64::from(token).wrapping_mul(mult[shift]);
        if shift == 0 {
            continue;
        }
        for head in 0..head_count {
            let col = (shift - 1) * head_count + head;
            out[col] = (rolling % u64::from(primes[col]) + u64::from(offsets[col])) as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the hashes; this one pins the rolling equation
    /// and the history's blocked positions.
    #[test]
    fn the_rolling_hash_and_history_are_exact() {
        let mut out = [0u32; 4];
        hash_values(
            &[1, 2, 3],
            &[1, 1, 1, 1],
            &[7, 7, 7, 7],
            &[0, 1, 2, 3],
            2,
            &mut out,
        );
        // shift 1: rolling = 1 ^ 2 = 3; shift 2: rolling = 3 ^ 3 = 0
        assert_eq!(out, [3, 4, 2, 3]);

        let meta = LAYERS[0];
        let mut h = History::default();
        let first = h.push(5, meta).expect("a valid id");
        let mut want = [0u32; COLUMNS];
        hash_values(
            &[5, PAD_ID, PAD_ID, PAD_ID],
            &meta.multipliers,
            &meta.primes,
            &meta.offsets,
            HEADS,
            &mut want,
        );
        assert_eq!(first, want);
        assert_eq!(h.tail, [5, DEAD, DEAD]);
        assert_eq!(h.position, 1);
        let saved = h.snapshot();
        let second = h.push(6, meta).expect("a valid id");
        hash_values(
            &[6, 5, PAD_ID, PAD_ID],
            &meta.multipliers,
            &meta.primes,
            &meta.offsets,
            HEADS,
            &mut want,
        );
        assert_eq!(second, want);
        h.rollback(saved);
        assert_eq!(h, saved);
        let dead = h.push(DEAD, meta).expect("a dead position");
        hash_values(
            &[PAD_ID; 4],
            &meta.multipliers,
            &meta.primes,
            &meta.offsets,
            HEADS,
            &mut want,
        );
        assert_eq!(dead, want);
        assert_eq!(h.tail, [DEAD, 5, DEAD]);
        assert_eq!(
            h.push(COMPRESSED_VOCAB as i32, meta),
            Err(Error::InvalidEngramCompressedId)
        );
        h.position = u64::MAX;
        assert_eq!(h.push(1, meta), Err(Error::InvalidEngramChunk));
        h.reset();
        assert_eq!(h, History::default());
    }

    /// Upstream has no walk for the map; this one pins `get` and the refusals
    /// (a synthetic blob cannot match the pinned digests).
    #[test]
    fn the_token_map_reads_and_refuses() {
        let bytes = [7u32, 2, 9].map(u32::to_le_bytes).concat();
        let map = TokenMap { bytes: &bytes };
        assert_eq!(map.get(0), Ok(7));
        assert_eq!(map.get(2), Ok(9));
        assert_eq!(map.get(3), Err(Error::InvalidEngramToken));
        assert_eq!(
            TokenMap::parse(&[0u8; 16]),
            Err(Error::InvalidEngramMetadata)
        );
        // the right size and magic but a wrong tokenizer digest
        let mut blob = vec![0u8; 96 + 2 * 232 + RAW_VOCAB * 4];
        blob[0..8].copy_from_slice(b"DSENGR01");
        for (i, v) in [RAW_VOCAB as u32, COMPRESSED_VOCAB, PAD_ID, 4, 8, 2]
            .into_iter()
            .enumerate()
        {
            blob[8 + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(TokenMap::parse(&blob), Err(Error::InvalidEngramTokenizer));
    }

    /// Upstream has no walk for the chunk: this one pins the length refusal and
    /// the pre-validation.
    #[test]
    fn the_chunk_validates_before_mutating() {
        let bytes = [5u32].map(u32::to_le_bytes).concat();
        let map = TokenMap { bytes: &bytes };
        let meta = LAYERS[0];
        let mut h = History::default();
        let mut out = [[0u32; COLUMNS]; 2];
        assert_eq!(
            hash_chunk(&mut h, map, meta, &[0], None, &mut out),
            Err(Error::InvalidEngramChunk)
        );
        assert_eq!(
            hash_chunk(&mut h, map, meta, &[0], Some(&[0, 0]), &mut out),
            Err(Error::InvalidEngramChunk)
        );
        assert_eq!(
            hash_chunk(&mut h, map, meta, &[0, 1], None, &mut out),
            Err(Error::InvalidEngramToken)
        );
        assert_eq!(h, History::default());
        hash_chunk(&mut h, map, meta, &[0, 0], Some(&[1, 0]), &mut out).expect("a chunk");
        assert_eq!(h.position, 2);
        assert_eq!(h.tail, [DEAD, 5, DEAD]);
    }
}
