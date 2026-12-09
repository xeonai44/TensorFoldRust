//! Row blocks' and states' names: SHA-256 over the identity, the tokens
//! through them, decoded spans and chunk starts.
//!
//! Port of `zig/src/core/rows_chain.zig` (163 lines).

use sha2::{Digest, Sha256};

/// A name: the full digest.
pub type Name = [u8; 32];
/// A name's first 16 bytes: its file's stem and the store's key.
pub type Stem = [u8; 16];
/// A decoded span [start, end).
pub type Span = [u32; 2];

pub fn stem(n: Name) -> Stem {
    n[..16].try_into().expect("16 bytes")
}

/// What every name of one store hashes first (upstream rows_chain.zig:16
/// Keying).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Keying {
    pub identity: u64,
    pub grid: u32,
    /// a page tier can include a full checkpoint/profile/tenant digest
    /// without changing old names
    pub context: Option<Name>,
    pub block: u32,
    pub lookahead: u32,
    pub planned: bool,
}

impl Keying {
    fn seed(&self) -> Name {
        let mut h = Sha256::new();
        h.update(b"tensorfold rows 1");
        if let Some(c) = self.context {
            h.update(b"full-context-v1");
            h.update(c);
        }
        words(
            &mut h,
            &[
                self.identity as u32,
                (self.identity >> 32) as u32,
                self.block,
                self.lookahead,
                u32::from(self.planned),
            ],
        );
        h.finalize().into()
    }
}

fn words(h: &mut Sha256, w: &[u32]) {
    for x in w {
        h.update(x.to_le_bytes());
    }
}

/// The tokens as their raw little-endian words (upstream's
/// `sliceAsBytes`; both targets are little-endian).
fn bytes_of(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|t| t.to_le_bytes()).collect()
}

/// The spans and starts of [lo, hi), each clipped to it, after their
/// counts (upstream rows_chain.zig:45 edges).
fn edges(h: &mut Sha256, spans: &[Span], starts: &[u32], lo: u32, hi: u32, planned: bool) {
    let crossing = |s: &Span| s[0] < hi && s[1] > lo;
    let n = spans.iter().filter(|s| crossing(s)).count() as u32;
    words(h, &[n]);
    for s in spans {
        if crossing(s) {
            words(h, &[s[0].max(lo), s[1].min(hi)]);
        }
    }
    if !planned {
        return;
    }
    let n = starts.iter().filter(|s| **s >= lo && **s < hi).count() as u32;
    words(h, &[n]);
    for s in starts {
        if *s >= lo && *s < hi {
            words(h, &[*s]);
        }
    }
}

/// The first chunk start at or past `at`, else `end` (upstream
/// rows_chain.zig:58 nextStart).
fn next_start(starts: &[u32], at: u32, end: u32) -> u32 {
    let mut best = end;
    for s in starts {
        if *s >= at && *s < best {
            best = *s;
        }
    }
    best
}

/// Names of blocks [0, n) of group `window` for a state at `at` (`tokens`
/// holds at + lookahead), into `out` (upstream rows_chain.zig:67 blocks).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn blocks(
    k: Keying,
    tokens: &[u32],
    spans: &[Span],
    starts: &[u32],
    at: u32,
    window: u32,
    n: u32,
    out: &mut [Name],
) {
    let mut d = k.seed();
    for (i, slot) in out.iter_mut().enumerate().take(n as usize) {
        let lo = i * k.block as usize;
        let hi = lo + k.block as usize;
        let mut h = Sha256::new();
        h.update(d);
        h.update(bytes_of(&tokens[lo..hi]));
        edges(&mut h, spans, starts, lo as u32, hi as u32, k.planned);
        d = h.finalize().into();
        let mut b = Sha256::new();
        b.update(d);
        words(&mut b, &[window, k.lookahead]);
        b.update(bytes_of(&tokens[hi..][..k.lookahead as usize]));
        if k.planned {
            let next = if starts.is_empty() && k.grid > 0 {
                at.min((hi as u32).div_ceil(k.grid) * k.grid)
            } else {
                next_start(starts, hi as u32, at)
            };
            words(&mut b, &[next]);
        }
        *slot = b.finalize().into();
    }
}

/// A state's name: its position, every token it read, its decoded spans
/// and (planned) its chunk starts below it (upstream rows_chain.zig:91
/// state).
pub fn state(k: Keying, tokens: &[u32], spans: &[Span], starts: &[u32], at: u32) -> Name {
    let mut h = Sha256::new();
    h.update(k.seed());
    words(&mut h, &[at, tokens.len() as u32]);
    h.update(bytes_of(tokens));
    edges(&mut h, spans, starts, 0, at, k.planned);
    h.finalize().into()
}

/// A name's stem in lowercase hex (a Name or a Stem): its file's name
/// before the extension (upstream rows_chain.zig:101 hex).
pub fn hex(n: &[u8]) -> [u8; 32] {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 32];
    for (i, b) in n[..16].iter().enumerate() {
        out[2 * i] = DIGITS[(b >> 4) as usize];
        out[2 * i + 1] = DIGITS[(b & 0xf) as usize];
    }
    out
}

/// A planned state's starts with its own position last (upstream
/// rows_chain.zig:157 withAt).
pub fn with_at(starts: &[u32], at: u32, planned: bool) -> Vec<u32> {
    if !planned {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(starts.len() + 1);
    out.extend_from_slice(starts);
    out.push(at);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blocks_name_follows_every_token_through_it_and_its_lookahead_never_a_later_one() {
        // upstream rows_chain.zig:105's test
        let k = Keying { identity: 9, block: 4, lookahead: 1, ..Keying::default() };
        let t1: Vec<u32> = (1..=10).collect();
        let mut t2 = t1.clone();
        t2[9] = 99; // past block 1's lookahead (token 8)
        let mut a = [[0u8; 32]; 2];
        let mut b = [[0u8; 32]; 2];
        blocks(k, &t1, &[], &[], 9, 0, 2, &mut a);
        blocks(k, &t2, &[], &[], 9, 0, 2, &mut b);
        assert_eq!(a, b);
        t2[8] = 77; // block 1's lookahead token
        blocks(k, &t2, &[], &[], 9, 0, 2, &mut b);
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
        t2 = t1.clone();
        t2[0] = 0; // block 0's tokens change every later block
        blocks(k, &t2, &[], &[], 9, 0, 2, &mut b);
        assert_ne!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
    }

    #[test]
    fn decoded_spans_a_planned_chunks_end_the_group_and_the_identity_all_move_a_name() {
        // upstream rows_chain.zig:125's test
        let k = Keying { identity: 9, block: 4, planned: true, ..Keying::default() };
        let t: Vec<u32> = (1..=12).collect();
        let mut base = [[0u8; 32]; 2];
        let mut x = [[0u8; 32]; 2];
        blocks(k, &t, &[], &[6, 12], 12, 0, 2, &mut base);
        blocks(k, &t, &[[5, 7]], &[6, 12], 12, 0, 2, &mut x); // a decoded span in block 1 only
        assert_eq!(base[0], x[0]);
        assert_ne!(base[1], x[1]);
        blocks(k, &t, &[], &[6, 10, 12], 12, 0, 2, &mut x); // block 1's last chunk ends at 10
        assert_eq!(base[0], x[0]);
        assert_ne!(base[1], x[1]);
        blocks(k, &t, &[], &[3, 6, 12], 12, 0, 2, &mut x); // a start inside block 0 moves both
        assert_ne!(base[0], x[0]);
        assert_ne!(base[1], x[1]);
        blocks(k, &t, &[], &[6, 12], 12, 7, 2, &mut x);
        assert_ne!(base[0], x[0]);
        blocks(
            Keying { identity: 8, ..k },
            &t, &[], &[6, 12], 12, 0, 2, &mut x,
        );
        assert_ne!(base[0], x[0]);
    }

    #[test]
    fn an_unplanned_familys_names_ignore_chunk_starts() {
        // upstream rows_chain.zig:145's test
        let k = Keying { identity: 9, block: 4, ..Keying::default() };
        let t: Vec<u32> = (1..=8).collect();
        let mut a = [[0u8; 32]; 2];
        let mut b = [[0u8; 32]; 2];
        blocks(k, &t, &[], &[3], 8, 0, 2, &mut a);
        blocks(k, &t, &[], &[2, 5], 8, 0, 2, &mut b);
        assert_eq!(a, b);
        assert_eq!(
            state(k, &t, &[], &[3], 8),
            state(k, &t, &[], &[2, 5], 8)
        );
    }

    #[test]
    fn the_stem_is_the_first_half_and_the_hex_is_lowercase() {
        let name: Name = [0xab; 32];
        assert_eq!(stem(name), [0xab; 16]);
        let text = hex(&name);
        assert_eq!(&text[..4], b"abab");
        assert!(with_at(&[8, 16], 24, true) == [8, 16, 24]);
        assert!(with_at(&[8], 24, false).is_empty());
    }
}
