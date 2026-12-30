//! Control carries a shared verify pass: each window's sequence and rows,
//! then their ids; both ranks run one pass.
//!
//! Port of the host half of `zig/src/families/flashnext/cuda_rank_verify.zig`
//! (`:10-76`): `max_windows`, `max_bytes`, `Frame::window`, `decode`,
//! `encode` and `ensure`, with all three walks of `cuda_rank_verify_test.zig`
//! (`:8`, `:32`, `:52`) mirrored.
//!
//! Gaps (device/session bound): `makeWindow` (`:78`),
//! `limitOf` (`:83`), and the rank send/receive collectives
//! (`send` `:87`, `receive` `:104`) depend on `cuda_rank_engine.Session`,
//! `cuda_prompt.Seq`, `cuda_rank_wire.Header` and `cuda_mtp.Draft`/`Ops`,
//! which wait for the rank-engine tranche.
//!
//! Labelled adaptations: stack arrays are zero-initialised in place of Zig
//! `undefined`; `ensure` takes `std::collections::HashMap` and a closure (or
//! `fn`) in place of `AutoHashMapUnmanaged` plus `comptime make`, inserting
//! only an `Ok` value so a failed make's key stays absent as upstream's
//! `errdefer remove` guarantees; `Frame` carries the payload lifetime.

use std::collections::HashMap;

use crate::cuda_mtp::{MAX_ROWS, ROUND_ROWS};
use crate::cuda_prompt_wt::VOCAB;

/// Windows a shared pass takes at most (a round's streams).
///
/// Upstream: `cuda_rank_verify.zig:10  pub const max_windows`.
pub const MAX_WINDOWS: usize = 32;
/// The bytes a frame can hold: every window's header, then a shared pass's
/// rows of ids.
///
/// Upstream: `cuda_rank_verify.zig:12  pub const max_bytes`.
pub const MAX_BYTES: usize = 12 * MAX_WINDOWS + 4 * ROUND_ROWS;

/// The shared verify refusals (upstream's inline error names; the
/// allocation failure comes from the caller's `make` in `ensure`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadRankFrame,
    DuplicateRankSequence,
    InvalidToken,
    OutOfDeviceMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadRankFrame => "BadRankFrame",
            Error::DuplicateRankSequence => "DuplicateRankSequence",
            Error::InvalidToken => "InvalidToken",
            Error::OutOfDeviceMemory => "OutOfDeviceMemory",
        })
    }
}

impl std::error::Error for Error {}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn write_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// A decoded frame: window w is sequence `ids[w]`, `rows[w]` token ids from
/// `tokens` in window order.
///
/// Upstream: `cuda_rank_verify.zig:15  pub const Frame`.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub count: usize,
    pub ids: [u64; MAX_WINDOWS],
    pub rows: [u32; MAX_WINDOWS],
    pub tokens: &'a [u8],
}

impl Frame<'_> {
    /// Window `w`'s token ids, each read from the frame's little-endian words.
    ///
    /// Upstream: `cuda_rank_verify.zig:22  Frame.window`.
    pub fn window<'o>(&self, w: usize, out: &'o mut [u32; MAX_ROWS]) -> &'o [u32] {
        let mut at: usize = 0;
        for &r in &self.rows[..w] {
            at += r as usize;
        }
        let n = self.rows[w] as usize;
        for (i, v) in out[..n].iter_mut().enumerate() {
            *v = read_u32(self.tokens, (at + i) * 4);
        }
        &out[..n]
    }
}

/// `count` windows from `payload`: exact length, 1 to `MAX_ROWS` rows each,
/// at most `limit` rows, distinct sequences.
///
/// Upstream: `cuda_rank_verify.zig:31  pub fn decode`.
///
/// # Errors
/// [`Error::BadRankFrame`] for a malformed frame, [`Error::DuplicateRankSequence`]
/// for a repeated sequence id, [`Error::InvalidToken`] for a token past the
/// vocabulary.
pub fn decode(payload: &[u8], count: usize, limit: usize) -> Result<Frame<'_>, Error> {
    if count == 0 || count > MAX_WINDOWS || payload.len() < 12 * count || payload.len() > MAX_BYTES
    {
        return Err(Error::BadRankFrame);
    }
    let mut f = Frame {
        count,
        ids: [0u64; MAX_WINDOWS],
        rows: [0u32; MAX_WINDOWS],
        tokens: &payload[12 * count..],
    };
    let mut rows: usize = 0;
    for w in 0..count {
        f.ids[w] = read_u64(payload, w * 12);
        f.rows[w] = read_u32(payload, w * 12 + 8);
        if f.ids[w] == 0 || f.rows[w] == 0 || f.rows[w] as usize > MAX_ROWS {
            return Err(Error::BadRankFrame);
        }
        for &prior in &f.ids[..w] {
            if prior == f.ids[w] {
                return Err(Error::DuplicateRankSequence);
            }
        }
        rows += f.rows[w] as usize;
    }
    if rows > limit || f.tokens.len() != 4 * rows {
        return Err(Error::BadRankFrame);
    }
    for i in 0..rows {
        if read_u32(f.tokens, i * 4) >= VOCAB as u32 {
            return Err(Error::InvalidToken);
        }
    }
    Ok(f)
}

/// The frame for `ids[w]`'s window `idss[w]` into `out`; refuses what
/// `decode` refuses at the same `limit`.
///
/// Upstream: `cuda_rank_verify.zig:48  pub fn encode`.
///
/// # Errors
/// [`Error::BadRankFrame`] for mismatched lengths, an oversized frame or a
/// frame `decode` refuses; [`Error::DuplicateRankSequence`];
/// [`Error::InvalidToken`].
pub fn encode<'o>(
    ids: &[u64],
    idss: &[&[u32]],
    limit: usize,
    out: &'o mut [u8],
) -> Result<&'o [u8], Error> {
    if ids.len() != idss.len() {
        return Err(Error::BadRankFrame);
    }
    let mut rows: usize = 0;
    for w in idss {
        rows = rows.checked_add(w.len()).ok_or(Error::BadRankFrame)?;
    }
    let n = 12usize
        .checked_mul(ids.len())
        .and_then(|h| rows.checked_mul(4).and_then(|r| h.checked_add(r)))
        .ok_or(Error::BadRankFrame)?;
    if n > out.len() {
        return Err(Error::BadRankFrame);
    }
    let mut at = 12 * ids.len();
    for (i, (&id, w)) in ids.iter().zip(idss.iter()).enumerate() {
        write_u64(out, i * 12, id);
        write_u32(out, i * 12 + 8, w.len() as u32);
        for &token in *w {
            write_u32(out, at, token);
            at += 4;
        }
    }
    let _ = decode(&out[..n], ids.len(), limit)?;
    Ok(&out[..n])
}

/// Every key in `map`, missing ones by `make(ctx, i)`, before any pointer is
/// taken; a failed make's key stays absent and earlier keys remain.
///
/// Upstream: `cuda_rank_verify.zig:68  pub fn ensure`.
///
/// # Errors
/// The error `make` returns; keys made before it stay inserted.
pub fn ensure<V, C, E>(
    map: &mut HashMap<u64, V>,
    keys: &[u64],
    ctx: &C,
    make: impl Fn(&C, usize) -> Result<V, E>,
) -> Result<(), E> {
    for (i, &key) in keys.iter().enumerate() {
        if map.contains_key(&key) {
            continue;
        }
        let value = make(ctx, i)?;
        map.insert(key, value);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_rank_verify_test.zig:8`.
    #[test]
    fn shared_verify_frame_one_and_32_windows_round_trip_in_window_order() {
        let mut raw = [0u8; MAX_BYTES];
        let one = encode(&[7], &[&[1u32, 2, 3][..]], 64, &mut raw).unwrap();
        let f1 = decode(one, 1, 64).unwrap();
        let mut row = [0u32; MAX_ROWS];
        assert_eq!(f1.ids[0], 7);
        assert_eq!(f1.window(0, &mut row), &[1, 2, 3]);
        let mut ids = [0u64; MAX_WINDOWS];
        let mut rows = [[0u32; 2]; MAX_WINDOWS];
        let mut idss: [&[u32]; MAX_WINDOWS] = [&[]; MAX_WINDOWS];
        for w in 0..MAX_WINDOWS {
            ids[w] = 100 + w as u64;
            rows[w] = [w as u32, (VOCAB - 1 - w) as u32];
        }
        for w in 0..MAX_WINDOWS {
            idss[w] = &rows[w];
        }
        let all = encode(&ids, &idss, 64, &mut raw).unwrap();
        assert_eq!(all.len(), 12 * 32 + 4 * 64);
        let f = decode(all, MAX_WINDOWS, 64).unwrap();
        for w in 0..MAX_WINDOWS {
            assert_eq!(ids[w], f.ids[w]);
            assert_eq!(f.window(w, &mut row), &rows[w]);
        }
    }

    /// Mirrors `cuda_rank_verify_test.zig:32`.
    #[test]
    fn shared_verify_frame_refused_before_any_state_moves() {
        let mut raw = [0u8; MAX_BYTES];
        let a: &[u32] = &[5];
        let b: &[u32] = &[6, 7];
        let good = encode(&[1, 2], &[a, b], 64, &mut raw).unwrap();
        assert_eq!(decode(good, 0, 64).unwrap_err(), Error::BadRankFrame);
        assert_eq!(
            decode(good, MAX_WINDOWS + 1, 64).unwrap_err(),
            Error::BadRankFrame
        );
        assert_eq!(
            decode(&good[..good.len() - 4], 2, 64).unwrap_err(),
            Error::BadRankFrame
        );
        let mut long = [0u8; MAX_BYTES];
        long[..good.len()].copy_from_slice(good);
        assert_eq!(
            decode(&long[..good.len() + 4], 2, 64).unwrap_err(),
            Error::BadRankFrame
        );
        // the total row bound: three windows of max_rows past a 64-row pass
        let wide = [1u32; MAX_ROWS];
        let wide_s: &[u32] = &wide;
        assert_eq!(
            encode(&[1, 2, 3], &[wide_s, wide_s, wide_s], 64, &mut raw).unwrap_err(),
            Error::BadRankFrame
        );
        let empty: &[u32] = &[];
        assert_eq!(
            encode(&[1], &[empty], 64, &mut raw).unwrap_err(),
            Error::BadRankFrame
        );
        let too_wide = [1u32; MAX_ROWS + 1];
        let too_wide_s: &[u32] = &too_wide;
        assert_eq!(
            encode(&[1], &[too_wide_s], 1024, &mut raw).unwrap_err(),
            Error::BadRankFrame
        );
        let one: &[u32] = &[1];
        assert_eq!(
            encode(&[4, 4], &[one, one], 64, &mut raw).unwrap_err(),
            Error::DuplicateRankSequence
        );
        let past: &[u32] = &[VOCAB as u32];
        assert_eq!(
            encode(&[1], &[past], 64, &mut raw).unwrap_err(),
            Error::InvalidToken
        );
        assert_eq!(
            encode(&[0], &[one], 64, &mut raw).unwrap_err(),
            Error::BadRankFrame
        );
    }

    /// Mirrors `cuda_rank_verify_test.zig:52`.
    #[test]
    fn shared_verify_frame_ensure_makes_every_missing_window_before_any_pointer_is_taken() {
        fn make(fail_at: &usize, i: usize) -> Result<[u8; 64], Error> {
            if i == *fail_at {
                return Err(Error::OutOfDeviceMemory);
            }
            Ok([i as u8; 64])
        }
        let mut map: HashMap<u64, [u8; 64]> = HashMap::new();
        let mut keys = [0u64; 40];
        for (i, k) in keys.iter_mut().enumerate() {
            *k = 1000 + i as u64;
        }
        ensure(&mut map, &keys, &usize::MAX, make).unwrap();
        let mut seen = [0usize; 40];
        for (i, k) in keys.iter().enumerate() {
            let p = map.get_mut(k).unwrap();
            assert_eq!(p[0], i as u8);
            seen[i] = p as *mut [u8; 64] as usize;
            for &prior in &seen[..i] {
                assert!(prior != seen[i]);
            }
        }
        // a failed make leaves its key absent and the four made before it in place
        let mut fresh: HashMap<u64, [u8; 64]> = HashMap::new();
        assert_eq!(
            ensure(&mut fresh, &keys[..8], &4usize, make),
            Err(Error::OutOfDeviceMemory)
        );
        assert_eq!(fresh.len(), 4);
        assert!(!fresh.contains_key(&keys[4]));
        for (i, k) in keys[..4].iter().enumerate() {
            assert_eq!(fresh.get(k).unwrap()[0], i as u8);
        }
    }
}
