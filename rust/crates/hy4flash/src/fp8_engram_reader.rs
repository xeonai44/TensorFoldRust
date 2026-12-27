//! Hy4-flash Engram row reader: host mode/rank declarations and the resident
//! slice range checks.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/engram_reader.zig` (195 lines). Device
//! file mapping (`Reader.open`'s header checks and `engram_fp8` / `engram_pack`
//! dependencies), `hashRank` (needs `engram_hash`), and the NVMe table wiring
//! stay gaps because those modules belong to the unported group A;
//! [`Reader::new_resident`], [`Reader::index_of_slot`], [`Reader::issue`] and
//! [`Reader::fetch_resident`] keep the exact range/refusal semantics.

use crate::fp8_partition::Share;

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
}
