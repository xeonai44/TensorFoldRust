//! Hy4-flash Engram row reader: host mode/rank declarations and the resident
//! slice range checks.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/engram_reader.zig` (195 lines). Device
//! file mapping (`Reader.open`'s header checks and `engram_fp8` / `engram_pack`
//! dependencies), the NVMe/resident table wiring (`Reader.open`'s header and
//! file checks) stay gaps; the pure host `hashRank` and
//! [`Reader::new_resident`], [`Reader::index_of_slot`], [`Reader::issue`] and
//! [`Reader::fetch_resident`] keep the exact range/refusal semantics.

use crate::fp8_config::Config;
use crate::fp8_engram_hash::{self, LAYERS, map_size};
use crate::fp8_partition::{Engram, Share};

/// Upstream: `engram_reader.zig:14  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Nvme,
    Resident,
}

/// Upstream: `engram_reader.zig:15  pub const default_cache_rows`.
pub const DEFAULT_CACHE_ROWS: u32 = 262_144;

/// Upstream: `engram_reader.zig:17  pub const Rank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rank {
    pub rank: usize,
    pub world: usize,
}

impl Default for Rank {
    fn default() -> Self {
        Rank { rank: 0, world: 1 }
    }
}

/// The reader's refusals (upstream's error names reached by the host half).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoEngramLayers,
    BadEngramSlot,
    BadEngramRows,
    BadEngramArgs,
    EngramRowOutsideShard,
    BadHy4EngramPack,
    UnexpectedTensor,
    ShortRead,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoEngramLayers => "NoEngramLayers",
            Error::BadEngramSlot => "BadEngramSlot",
            Error::BadEngramRows => "BadEngramRows",
            Error::BadEngramArgs => "BadEngramArgs",
            Error::EngramRowOutsideShard => "EngramRowOutsideShard",
            Error::BadHy4EngramPack => "BadHy4EngramPack",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::ShortRead => "ShortRead",
        })
    }
}

impl std::error::Error for Error {}

/// Hashes `tokens` at `positions` into this rank's `part.heads` global row
/// ids and active mask (`engram_reader.zig:20  pub fn hashRank`).
///
/// `out_idx` holds `tokens.len() * part.heads.len` row ids (each token's
/// slot's heads), `out_mask` one byte per token: 1 unless the token is an
/// Engram-masked padding/image/video token.
///
/// Labelled adaptations: a `map` shorter than the 120,818-entry table, an
/// unknown `slot` or a head share outside the 16 heads return the named
/// refusals instead of trapping; upstream's callers validate the map with
/// `engram_hash.checkMap` and build `part` via `partition.Engram.of`.
///
/// # Errors
/// [`Error::BadEngramArgs`] for mismatched slice lengths, a short map or a
/// head share past the 16 heads; [`Error::BadEngramSlot`] for a slot outside
/// the four release layers.
#[allow(clippy::too_many_arguments)] // upstream `hashRank` takes these eight inputs
pub fn hash_rank(
    c: &Config,
    slot: usize,
    part: Engram,
    map: &[u8],
    tokens: &[u32],
    positions: &[u32],
    out_idx: &mut [i64],
    out_mask: &mut [u8],
) -> Result<(), Error> {
    let heads = part.heads.len;
    let want_idx = tokens
        .len()
        .checked_mul(heads)
        .ok_or(Error::BadEngramArgs)?;
    if tokens.len() != positions.len()
        || out_mask.len() != tokens.len()
        || out_idx.len() != want_idx
    {
        return Err(Error::BadEngramArgs);
    }
    if map.len() < map_size * 4 {
        return Err(Error::BadEngramArgs);
    }
    let l = LAYERS.get(slot).ok_or(Error::BadEngramSlot)?;
    let lo = part.heads.lo;
    let hi = lo.checked_add(heads).ok_or(Error::BadEngramArgs)?;
    if hi > fp8_engram_hash::heads {
        return Err(Error::BadEngramArgs);
    }
    for (i, &tok) in tokens.iter().enumerate() {
        out_mask[i] = u8::from(!c.is_engram_masked(tok));
        let all = fp8_engram_hash::rows(l, map, tokens, positions, i, c.engram_pad);
        let dst = &mut out_idx[i * heads..][..heads];
        for (o, id) in dst.iter_mut().zip(&all[lo..hi]) {
            *o = i64::from(*id);
        }
    }
    Ok(())
}

/// Host-side resident reader: one owned slice per opened Engram layer's shard
/// (`engram_reader.zig:52  pub const Reader`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reader {
    pub mode: Mode,
    pub row_bytes: usize,
    pub slots: Vec<usize>,
    pub shares: Vec<Share>,
    pub resident: Vec<Vec<u8>>,
}

impl Reader {
    /// Builds the resident mode of `Reader` from already-loaded shard bytes.
    ///
    /// Upstream: `engram_reader.zig:65  Reader.open`'s resident branch
    /// (`loadResidentSlice` is the file-reading gap).
    ///
    /// # Errors
    /// [`Error::NoEngramLayers`] for no slots, [`Error::BadEngramRows`] for
    /// mismatched lengths or a slice not `share.len * row_bytes` long.
    pub fn new_resident(
        slots: Vec<usize>,
        shares: Vec<Share>,
        row_bytes: usize,
        resident: Vec<Vec<u8>>,
    ) -> Result<Reader, Error> {
        if slots.is_empty() {
            return Err(Error::NoEngramLayers);
        }
        if shares.len() != slots.len() || resident.len() != slots.len() || row_bytes == 0 {
            return Err(Error::BadEngramRows);
        }
        for (share, buf) in shares.iter().zip(&resident) {
            let want = share
                .len
                .checked_mul(row_bytes)
                .ok_or(Error::BadEngramRows)?;
            if buf.len() != want {
                return Err(Error::BadEngramRows);
            }
        }
        Ok(Reader {
            mode: Mode::Resident,
            row_bytes,
            slots,
            shares,
            resident,
        })
    }

    /// Upstream: `engram_reader.zig:158  Reader.indexOfSlot`.
    #[must_use]
    pub fn index_of_slot(&self, slot: usize) -> Option<usize> {
        self.slots.iter().position(|&s| s == slot)
    }

    /// The resident-mode range check of `issue`
    /// (`engram_reader.zig:163  Reader.issue`); NVMe prefetch is the
    /// `engram_nvme::Rows::issue` no-op.
    ///
    /// # Errors
    /// [`Error::BadEngramSlot`] or [`Error::EngramRowOutsideShard`].
    pub fn issue(&self, slot_idx: usize, idx: &[i64]) -> Result<(), Error> {
        let Some(share) = self.shares.get(slot_idx) else {
            return Err(Error::BadEngramSlot);
        };
        for &id in idx {
            let out_of_shard = if id < 0 {
                true
            } else {
                let u = id as usize;
                u < share.lo || u >= share.lo + share.len
            };
            if out_of_shard {
                return Err(Error::EngramRowOutsideShard);
            }
        }
        Ok(())
    }

    /// Fetches `idx` global row ids from the resident shard into `out` as
    /// contiguous `row_bytes` records.
    ///
    /// Upstream: `engram_reader.zig:176  Reader.fetch` (resident branch).
    ///
    /// # Errors
    /// [`Error::BadEngramSlot`], [`Error::BadEngramRows`], or
    /// [`Error::EngramRowOutsideShard`].
    pub fn fetch_resident(
        &self,
        slot_idx: usize,
        idx: &[i64],
        out: &mut [u8],
    ) -> Result<(), Error> {
        let Some(share) = self.shares.get(slot_idx) else {
            return Err(Error::BadEngramSlot);
        };
        let Some(src) = self.resident.get(slot_idx) else {
            return Err(Error::BadEngramSlot);
        };
        let rb = self.row_bytes;
        let want = idx.len().checked_mul(rb).ok_or(Error::BadEngramRows)?;
        if out.len() != want {
            return Err(Error::BadEngramRows);
        }
        for (k, &id) in idx.iter().enumerate() {
            if id < 0 {
                return Err(Error::EngramRowOutsideShard);
            }
            let u = id as usize;
            if u < share.lo || u >= share.lo + share.len {
                return Err(Error::EngramRowOutsideShard);
            }
            let off = (u - share.lo) * rb;
            out[k * rb..][..rb].copy_from_slice(&src[off..][..rb]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the resident shard range checks and copy semantics of
    /// `Reader.issue`/`Reader.fetch` (engram_reader.zig has no upstream test
    /// block; the file-opening half awaits group A's `engram_hash`/`engram_pack`).
    #[test]
    fn port_added_resident_reader_range_checks_and_fetch() {
        assert_eq!(DEFAULT_CACHE_ROWS, 262_144);
        assert_eq!(Mode::default(), Mode::Nvme);
        assert_eq!(
            Reader::new_resident(vec![], vec![], 4, vec![]),
            Err(Error::NoEngramLayers)
        );
        let share = Share { lo: 10, len: 3 };
        let buf: Vec<u8> = (0..12u8).map(|i| i + 1).collect();
        let r = Reader::new_resident(vec![0], vec![share], 4, vec![buf.clone()]).expect("reader");
        assert_eq!(r.index_of_slot(0), Some(0));
        assert_eq!(r.index_of_slot(1), None);
        r.issue(0, &[10, 12]).expect("in shard");
        assert_eq!(r.issue(0, &[9]), Err(Error::EngramRowOutsideShard));
        assert_eq!(r.issue(0, &[13]), Err(Error::EngramRowOutsideShard));
        assert_eq!(r.issue(0, &[-1]), Err(Error::EngramRowOutsideShard));
        assert_eq!(r.issue(1, &[10]), Err(Error::BadEngramSlot));
        let mut out = [0u8; 8];
        r.fetch_resident(0, &[12, 10], &mut out).expect("fetch");
        assert_eq!(out, [9, 10, 11, 12, 1, 2, 3, 4]);
        assert_eq!(
            r.fetch_resident(0, &[10], &mut out),
            Err(Error::BadEngramRows)
        );
        assert_eq!(
            r.fetch_resident(0, &[13], &mut out[..4]),
            Err(Error::EngramRowOutsideShard)
        );
        assert_eq!(
            r.fetch_resident(2, &[10], &mut out[..4]),
            Err(Error::BadEngramSlot)
        );
        assert_eq!(
            Reader::new_resident(vec![0], vec![share], 4, vec![vec![0u8; 8]]),
            Err(Error::BadEngramRows)
        );
        let wrong_len = Share { lo: 4, len: 2 };
        assert_eq!(
            Reader::new_resident(vec![0], vec![wrong_len], 4, vec![buf]),
            Err(Error::BadEngramRows)
        );
    }

    fn release() -> Config {
        let mut why = crate::fp8_config::Why::default();
        crate::fp8_config::parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release config parses")
    }

    fn lookup_map() -> Vec<u8> {
        let mut map = vec![0u8; map_size * 4];
        for i in 0..map_size {
            let v = (i % 92_620) as i32;
            map[i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        map
    }

    /// Port-added (upstream `engram_reader.zig` has no inline test): pins
    /// `hashRank` over the release trace table for every world's head share,
    /// the masked-token byte, and the named refusals.
    #[test]
    fn port_added_hash_rank_matches_the_release_rows_for_every_rank_share() {
        let c = release();
        let mut why = crate::fp8_config::Why::default();
        crate::fp8_engram_hash::check(&c, &mut why).expect("release engram table");
        let map = lookup_map();
        crate::fp8_engram_hash::check_map(&map, &mut why).expect("lookup map");
        let tokens = [10u32, c.engram_pad, c.image_token, 5, 120_900];
        let positions = [0u32, 1, 2, 3, 4];
        for world in [1usize, 2, 4] {
            for rank in 0..world {
                let part = Engram::of(&c, rank, world).expect("engram share");
                for (slot, layer) in LAYERS.iter().enumerate() {
                    let heads = part.heads.len;
                    let mut out_idx = vec![-1i64; tokens.len() * heads];
                    let mut out_mask = vec![0u8; tokens.len()];
                    hash_rank(
                        &c,
                        slot,
                        part,
                        &map,
                        &tokens,
                        &positions,
                        &mut out_idx,
                        &mut out_mask,
                    )
                    .expect("hash rank");
                    for i in 0..tokens.len() {
                        let all = fp8_engram_hash::rows(
                            layer,
                            &map,
                            &tokens,
                            &positions,
                            i,
                            c.engram_pad,
                        );
                        let lo = part.heads.lo;
                        for h in 0..heads {
                            assert_eq!(out_idx[i * heads + h], i64::from(all[lo + h]));
                        }
                        assert_eq!(
                            out_mask[i],
                            u8::from(!c.is_engram_masked(tokens[i])),
                            "token {i}"
                        );
                    }
                    assert_eq!(out_mask[0], 1);
                    assert_eq!(out_mask[1], 0);
                    assert_eq!(out_mask[2], 0);
                }
            }
        }

        let part = Engram::of(&c, 0, 1).expect("engram share");
        let mut out_idx = vec![0i64; tokens.len() * part.heads.len];
        let mut out_mask = vec![0u8; tokens.len()];
        assert_eq!(
            hash_rank(
                &c,
                0,
                part,
                &map,
                &tokens[..2],
                &positions,
                &mut out_idx,
                &mut out_mask,
            ),
            Err(Error::BadEngramArgs)
        );
        assert_eq!(
            hash_rank(
                &c,
                0,
                part,
                &map,
                &tokens,
                &positions,
                &mut out_idx[..3],
                &mut out_mask,
            ),
            Err(Error::BadEngramArgs)
        );
        assert_eq!(
            hash_rank(
                &c,
                0,
                part,
                &map,
                &tokens,
                &positions,
                &mut out_idx,
                &mut out_mask[..3],
            ),
            Err(Error::BadEngramArgs)
        );
        assert_eq!(
            hash_rank(
                &c,
                LAYERS.len(),
                part,
                &map,
                &tokens,
                &positions,
                &mut out_idx,
                &mut out_mask,
            ),
            Err(Error::BadEngramSlot)
        );
        assert_eq!(
            hash_rank(
                &c,
                0,
                part,
                &map[..16],
                &tokens,
                &positions,
                &mut out_idx,
                &mut out_mask,
            ),
            Err(Error::BadEngramArgs)
        );
    }
}
