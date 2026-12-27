//! Hy4-flash 256-tok paged KV pool geometry across MLA and 4:1 group keys.
//!
//! Port of `zig/src/families/hy4_flash/fp8/pages.zig` (278 lines). The host
//! page geometry, layout, environment admission (`pagedBy`), page-table bound
//! checks and pool-pointer arithmetic are ported. `Pages.init` device
//! allocation, `uploadTable`/`recordFollowerMap`/`uploadStepTables` GPU copies
//! and `dropCheckpointCache`'s Linux madvise are runtime and omitted.
#![allow(non_upper_case_globals)]

use crate::fp8_cache::{index_row_bytes, mla_row_bytes_of, tail_index_rows};

/// Upstream `model.zig:29  pub const max_window`.
pub const max_window: usize = 16;
/// Upstream: `pages.zig:13  pub const page_tokens`.
pub const page_tokens: u32 = 256;
/// Upstream `index.zig` ratio.
pub const index_ratio: usize = 4;
/// Upstream `index.zig` dim.
pub const index_dim: usize = 128;
/// Upstream: `pages.zig:14  pub const page_groups` (64 4-token groups per page).
pub const page_groups: usize = page_tokens as usize / index_ratio;
/// Upstream: `pages.zig:20  pub const gk_chunk_bytes` (16,384 B).
pub const gk_chunk_bytes: usize = page_groups * index_dim * 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadStreamCount,
    KvShareWithoutPages,
    BadKvPagesEnv,
    PageTableOverflow,
    PageOutOfBounds,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadStreamCount => "BadStreamCount",
            Error::KvShareWithoutPages => "KvShareWithoutPages",
            Error::BadKvPagesEnv => "BadKvPagesEnv",
            Error::PageTableOverflow => "PageTableOverflow",
            Error::PageOutOfBounds => "PageOutOfBounds",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Upstream: `pages.zig:22  pub fn mlaChunkBytes`.
#[must_use]
pub fn mla_chunk_bytes(kv8: bool) -> usize {
    page_tokens as usize * mla_row_bytes_of(kv8)
}

/// Upstream: `pages.zig:26  pub fn pageBytes`.
#[must_use]
pub fn page_bytes(n_indexed: usize, kv8: bool) -> u64 {
    n_indexed as u64 * (mla_chunk_bytes(kv8) + gk_chunk_bytes) as u64
}

/// Upstream: `pages.zig:30  pub fn tableStride`.
#[must_use]
pub fn table_stride(context: usize) -> usize {
    context.div_ceil(page_tokens as usize).max(1)
}

/// Upstream: `pages.zig:34  pub fn needPages`.
#[must_use]
pub fn need_pages(prompt: usize, max_new: usize) -> usize {
    let total = prompt + max_new + max_window;
    total.div_ceil(page_tokens as usize).max(1)
}

fn parse_flag(raw: Option<&str>) -> Result<bool, Error> {
    match raw {
        None => Ok(true),
        Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(_) => Err(Error::BadKvPagesEnv),
    }
}

/// Upstream: `pages.zig:39  pub fn pagedBy`.
///
/// # Errors
/// `BadKvPagesEnv` for a flag other than 0/1; `KvShareWithoutPages` when a
/// shared pool asks for copies.
pub fn paged_by(share: usize, pages_env: Option<&str>) -> Result<bool, Error> {
    let on = parse_flag(pages_env)?;
    if share > 0 && !on {
        return Err(Error::KvShareWithoutPages);
    }
    Ok(on)
}

/// Upstream: `pages.zig:46  pub fn pagedWanted` (the environment reads are the
/// caller's; this parses the same `TF_HY4_KV_PAGES` value against a share).
///
/// # Errors
/// See [`paged_by`].
pub fn paged_wanted(share: usize, pages_env: Option<&str>) -> Result<bool, Error> {
    paged_by(share, pages_env)
}

/// Host layout summary `Pages.layout` returns.
///
/// Upstream: `core/kv_pool.zig` `Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub fixed_bytes: u64,
    pub token_bytes: u64,
    pub page_tokens: u32,
    pub snap_bytes: u64,
}

/// Upstream `model.zig:511  Model.fixedSeqBytes`.
#[must_use]
pub fn fixed_seq_bytes(n_sliding: usize, n_indexed: usize, ring_slots: usize, kv8: bool) -> u64 {
    let tail_b = n_indexed as u64 * tail_index_rows as u64 * index_row_bytes as u64;
    n_sliding as u64 * ring_slots as u64 * mla_row_bytes_of(kv8) as u64 + tail_b
}

/// Upstream: `pages.zig:54  pub fn layout`.
#[must_use]
pub fn layout(
    n_sliding: usize,
    n_indexed: usize,
    kv8: bool,
    ring_slots: usize,
    context: usize,
) -> Layout {
    let pb = page_bytes(n_indexed, kv8);
    let fixed = fixed_seq_bytes(n_sliding, n_indexed, ring_slots, kv8)
        + context as u64 * 4
        + table_stride(context) as u64 * 4;
    Layout {
        fixed_bytes: fixed,
        token_bytes: if pb > 0 { pb / u64::from(page_tokens) } else { 4 },
        page_tokens,
        snap_bytes: 0,
    }
}

/// Host arithmetic of `Pages`' arena layout and pointer lookups (no device
/// buffer). `base` is the arena's device address.
///
/// Upstream: `pages.zig:67  pub const Pages` (the pointer/size helpers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageArena {
    pub base: u64,
    pub n_indexed: usize,
    pub n_pages: usize,
    pub kv8: bool,
    pub streams: usize,
    pub pt_stride: usize,
    pub page_bytes: u64,
}

impl PageArena {
    /// Upstream: `pages.zig:78  Pages.init` argument guard.
    ///
    /// # Errors
    /// `BadStreamCount` when `streams` is 0 or past the model's 32 slots.
    pub fn validate_streams(streams: usize) -> Result<(), Error> {
        if streams == 0 || streams > crate::fp8_batch::max_slots {
            return Err(Error::BadStreamCount);
        }
        Ok(())
    }

    /// Upstream: `pages.zig:147  Pages.slotTablePtr`.
    #[must_use]
    pub fn slot_table_ptr(&self, slot: usize) -> u64 {
        self.base + slot as u64 * self.pt_stride as u64 * 4
    }

    /// Upstream: `pages.zig:151  Pages.mlaRowPtr`.
    #[must_use]
    pub fn mla_row_ptr(&self, ord: usize, page_id: u32, in_page: usize) -> u64 {
        let rb = mla_row_bytes_of(self.kv8);
        let mla_bases = self.base;
        mla_bases + (page_id as usize * page_tokens as usize + in_page) as u64 * rb as u64
            + ord as u64 * self.n_pages as u64 * mla_chunk_bytes(self.kv8) as u64
    }

    /// Upstream: `pages.zig:156  Pages.gkRowPtr`.
    #[must_use]
    pub fn gk_row_ptr(&self, ord: usize, page_id: u32, group_in_page: usize) -> u64 {
        let mla_total = self.n_indexed * self.n_pages * mla_chunk_bytes(self.kv8);
        let gk_bases = self.base + mla_total as u64;
        gk_bases
            + ord as u64 * self.n_pages as u64 * gk_chunk_bytes as u64
            + (page_id as usize * page_groups + group_in_page) as u64 * index_dim as u64 * 2
    }

    /// Upstream: `pages.zig:162  Pages.uploadTable`'s bounds checks and destination.
    ///
    /// # Errors
    /// `PageTableOverflow` or `PageOutOfBounds`.
    pub fn check_table(&self, slot: usize, ids: &[u32], from: usize) -> Result<Option<u64>, Error> {
        if ids.is_empty() {
            return Ok(None);
        }
        if slot >= self.streams || from + ids.len() > self.pt_stride {
            return Err(Error::PageTableOverflow);
        }
        for &id in ids {
            if id as usize >= self.n_pages {
                return Err(Error::PageOutOfBounds);
            }
        }
        Ok(Some(self.base + (slot * self.pt_stride + from) as u64 * 4))
    }

    /// Upstream: `pages.zig:196  Pages.blobChunk`.
    #[must_use]
    pub fn blob_chunk(&self) -> u64 {
        mla_chunk_bytes(self.kv8) as u64
    }

    /// Upstream: `pages.zig:200  Pages.blobRegions`.
    #[must_use]
    pub fn blob_regions(&self) -> usize {
        self.n_indexed.max(1)
    }

    /// Upstream: `pages.zig:204  Pages.blobPagesFor` (delegating to
    /// `core/kv_prompts.zig:128  Blob.pagesFor`).
    #[must_use]
    pub fn blob_pages_for(&self, bytes: u64) -> usize {
        if bytes == 0 || self.n_indexed == 0 {
            return 0;
        }
        let page = self.blob_chunk() * self.blob_regions() as u64;
        bytes.div_ceil(page) as usize
    }

    /// Upstream: `pages.zig:209  Pages.blobPieceAt`.
    #[must_use]
    pub fn blob_piece_at(&self, region: usize, id: u32) -> u64 {
        self.base
            + region as u64 * self.n_pages as u64 * mla_chunk_bytes(self.kv8) as u64
            + id as u64 * self.blob_chunk()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pages.zig:258  test "hy4 pages: 256-token page geometry matches per-token BF16 and FP8 KV byte counts"`.
    #[test]
    fn page_geometry_matches_per_token_bf16_and_fp8_kv_byte_counts() {
        assert_eq!(page_bytes(12, true), 2_211_840);
        assert_eq!(page_bytes(12, true) / u64::from(page_tokens), 8_640);
        assert_eq!(page_bytes(12, false), 3_735_552);
        assert_eq!(page_bytes(12, false) / u64::from(page_tokens), 14_592);
        assert_eq!(table_stride(1_048_576), 4096);
        assert!(paged_by(32, None).expect("default on"));
        assert!(paged_by(0, Some("1")).expect("explicit on"));
        assert!(paged_by(0, None).expect("default on"));
        assert!(!paged_by(0, Some("0")).expect("explicit off"));
        assert_eq!(paged_by(16, Some("0")), Err(Error::KvShareWithoutPages));
    }

    /// Port-added: `needPages`, `layout` and the `PageArena` pointer helpers.
    #[test]
    fn port_added_need_pages_layout_and_arena_pointers() {
        assert_eq!(need_pages(0, 0), 1);
        assert_eq!(need_pages(240, 0), 1); // 240 + 16 = 256 -> 1
        assert_eq!(need_pages(241, 0), 2);
        assert_eq!(need_pages(1000, 100), 5); // 1116 -> ceil/256 = 5
        let l = layout(30, 12, false, 4608, 1_048_576);
        assert_eq!(l.page_tokens, 256);
        assert_eq!(l.snap_bytes, 0);
        assert_eq!(l.token_bytes, 14_592);
        assert_eq!(l.fixed_bytes, fixed_seq_bytes(30, 12, 4608, false) + 1_048_576 * 4 + 4096 * 4);
        let fp8 = layout(30, 12, true, 4608, 4096);
        assert_eq!(fp8.token_bytes, 8_640);
        assert_eq!(fp8.fixed_bytes, fixed_seq_bytes(30, 12, 4608, true) + 4096 * 4 + 16 * 4);

        let arena = PageArena {
            base: 0x1000_0000,
            n_indexed: 12,
            n_pages: 4,
            kv8: true,
            streams: 3,
            pt_stride: 16,
            page_bytes: page_bytes(12, true),
        };
        assert_eq!(PageArena::validate_streams(0), Err(Error::BadStreamCount));
        assert_eq!(PageArena::validate_streams(33), Err(Error::BadStreamCount));
        assert_eq!(PageArena::validate_streams(32), Ok(()));
        assert_eq!(arena.slot_table_ptr(2), 0x1000_0000 + 2 * 16 * 4);
        assert_eq!(arena.mla_row_ptr(0, 0, 0), 0x1000_0000);
        assert_eq!(arena.mla_row_ptr(1, 2, 3), 0x1000_0000 + (4 * mla_chunk_bytes(true) + (2 * 256 + 3) * 656) as u64);
        let gk = arena.gk_row_ptr(2, 1, 5);
        let mla_total = 12 * 4 * mla_chunk_bytes(true) as u64;
        let expected = 0x1000_0000 + mla_total + (2 * 4 * gk_chunk_bytes + (page_groups + 5) * 256) as u64;
        assert_eq!(gk, expected);
        assert!(arena.check_table(2, &[0, 3], 15).is_err()); // overflow
        assert_eq!(arena.check_table(3, &[0], 0), Err(Error::PageTableOverflow));
        assert_eq!(arena.check_table(0, &[4], 0), Err(Error::PageOutOfBounds));
        assert_eq!(arena.check_table(0, &[], 0), Ok(None));
        assert_eq!(arena.check_table(0, &[1, 2], 3), Ok(Some(0x1000_0000 + 3 * 4)));
        assert_eq!(arena.blob_chunk(), mla_chunk_bytes(true) as u64);
        assert_eq!(arena.blob_regions(), 12);
        let bytes = (arena.blob_chunk() * 12) * 2 + 1;
        assert_eq!(arena.blob_pages_for(bytes), 3);
        assert_eq!(arena.blob_pages_for(0), 0);
        assert_eq!(arena.blob_piece_at(1, 2), 0x1000_0000 + (4 * mla_chunk_bytes(true) + 2 * mla_chunk_bytes(true)) as u64);
    }
}
