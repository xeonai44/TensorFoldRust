//! GLM paged-cache disk admission and geometry: the header front, the worker
//! memory split, the TF_KV_SHARE/TF_KV_PAGE_DISK switch and the state-read
//! interval copy.
//!
//! Port of `zig/src/native/cuda_glm_page_disk.zig` (199 lines): `front_max`,
//! `memoryLimits`, `wanted`, `accepts`, `Bridge.copy`/`readTotal`'s pure
//! arithmetic and the layout predicate of `attach`. The page/state codec and
//! rank wire stay in the CUDA/GLM runtime layer.

use tensorfold_engine::open::Open;

/// The on-disk state header (8 u64 words: len, at, mtp, base, mtp_base, cur, shared, world).
///
/// Upstream: `glm/cuda_page_disk.zig:14  pub const Header`.
pub const HEADER_BYTES: u64 = 64;

/// Bytes before the per-rank headers: the world count and `8` headers at most.
///
/// Upstream: `cuda_glm_page_disk.zig:9  const front_max`.
pub const FRONT_MAX: u64 = 8 + 8 * HEADER_BYTES;

/// The worker buffers a paged-disk tier draws from available memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryLimits {
    pub staging: u64,
    pub reads: u64,
}

/// Worker buffers consume the free startup reserve, leaving at least 2 GiB outside this tier.
///
/// Upstream: `cuda_glm_page_disk.zig:132  pub fn memoryLimits`.
#[must_use]
pub fn memory_limits(available: u64) -> MemoryLimits {
    let room = available.saturating_sub(2 << 30);
    let staging = (1u64 << 30).min(room / 8);
    MemoryLimits {
        staging,
        reads: (16u64 << 30).min(room - staging),
    }
}

/// Bytes of a state at `at` in the header's front: `8 + world * sizeOf(Header)`.
///
/// Upstream: `cuda_glm_page_disk.zig:61  fn readTotal`.
#[must_use]
pub fn read_total(world: u64, header_lens: &[u64]) -> Option<u64> {
    let mut n: u64 = 8u64.checked_add(world.checked_mul(HEADER_BYTES)?)?;
    for len in header_lens.iter().take(world as usize) {
        n = n.checked_add(*len)?;
    }
    Some(n)
}

/// The interval copy `Bridge.copy`: bytes overlapping `[at, at + bytes.len())`
/// land at `out[lo - off .. hi - off]`.
///
/// Upstream: `cuda_glm_page_disk.zig:82  fn copy`.
pub fn copy_overlap(out: &mut [u8], off: u64, at: u64, bytes: &[u8]) {
    let lo = off.max(at);
    let hi = (off + out.len() as u64).min(at + bytes.len() as u64);
    if lo < hi {
        let dst = (lo - off) as usize;
        let src = (lo - at) as usize;
        let n = (hi - lo) as usize;
        out[dst..dst + n].copy_from_slice(&bytes[src..src + n]);
    }
}

/// Whether `attach`'s layout gate passes: shared pages with an arena, at most
/// 8 ranks, and a page large enough for the header front.
///
/// Upstream: `cuda_glm_page_disk.zig:136  pub fn attach` first check.
#[must_use]
pub fn layout_ok(share_pages: bool, has_pages: bool, has_arena: bool, world: u64, page_bytes: u64) -> bool {
    share_pages && has_pages && has_arena && world <= 8 && page_bytes >= FRONT_MAX
}

/// Whether the paged-disk tier is requested: the profile's TF_KV_PAGE_DISK is
/// exactly "1", sharing is on, conversation states are kept under a learn root
/// and the family is GLM CUDA.
///
/// Upstream: `cuda_glm_page_disk.zig:166  pub fn wanted`.
#[must_use]
pub fn wanted(
    glm_serves: bool,
    share: bool,
    o: &Open<'_>,
    page_disk_flag: Option<&str>,
) -> bool {
    page_disk_flag == Some("1")
        && share
        && o.learn_conversations
        && o.learn.is_some()
        && glm_serves
}

/// The TF_KV_SHARE prompt-cache disk admission: a share with conversation
/// states needs GLM CUDA and `TF_KV_PAGE_DISK=1`.
///
/// Upstream: `cuda_glm_page_disk.zig:180  pub fn accepts`.
pub fn accepts(
    glm_serves: bool,
    share: bool,
    o: &Open<'_>,
    page_disk_flag: Option<&str>,
) -> Result<(), &'static str> {
    if !o.learn_conversations || !share || wanted(glm_serves, share, o, page_disk_flag) {
        return Ok(());
    }
    Err("--prompt-cache-disk with TF_KV_SHARE needs GLM CUDA and TF_KV_PAGE_DISK=1")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn open<'a>(model_type: &'a str) -> Open<'a> {
        Open::new(Path::new("d"), model_type)
    }

    /// Upstream: `cuda_glm_page_disk.zig` `memoryLimits`: at least 2 GiB stays
    /// outside the tier, staging is capped at 1 GiB (an eighth of room), reads
    /// at 16 GiB.
    #[test]
    fn port_added_memory_limits_leave_two_gib_and_cap_staging_and_reads() {
        assert_eq!(memory_limits(1 << 30), MemoryLimits { staging: 0, reads: 0 });
        assert_eq!(memory_limits(2 << 30), MemoryLimits { staging: 0, reads: 0 });
        assert_eq!(
            memory_limits(3 << 30),
            MemoryLimits { staging: 128 << 20, reads: (1 << 30) - (128 << 20) }
        );
        let small = memory_limits(6 << 30); // room 4 GiB: staging 512 MiB, reads 3.5 GiB
        assert_eq!(small.staging, 512 << 20);
        assert_eq!(small.reads, (4 << 30) - (512 << 20));
        let big = memory_limits(64 << 30);
        assert_eq!(big.staging, 1 << 30);
        assert_eq!(big.reads, 16 << 30);
    }

    /// Upstream: `cuda_glm_page_disk.zig` `wanted`/`accepts`: a share with
    /// conversation states is refused unless GLM and TF_KV_PAGE_DISK=1.
    #[test]
    fn wanted_and_accepts_require_glm_share_conversations_and_the_page_disk_switch() {
        let mut o = open("glm5_next");
        o.learn = Some("/learn");
        o.learn_conversations = true;
        assert!(wanted(true, true, &o, Some("1")));
        assert!(!wanted(true, true, &o, Some("0")));
        assert!(!wanted(true, true, &o, None));
        assert!(!wanted(false, true, &o, Some("1")));
        assert!(!wanted(true, false, &o, Some("1")));
        let mut no_talks = o.clone();
        no_talks.learn_conversations = false;
        assert!(!wanted(true, true, &no_talks, Some("1")));
        // accepts: plain or non-sharing opens pass; sharing without the tier refuses by name
        assert!(accepts(false, false, &o, None).is_ok());
        assert!(accepts(false, true, &o, None).is_err());
        assert_eq!(
            accepts(false, true, &o, None).unwrap_err(),
            "--prompt-cache-disk with TF_KV_SHARE needs GLM CUDA and TF_KV_PAGE_DISK=1"
        );
        assert!(accepts(true, true, &o, Some("1")).is_ok());
        assert!(accepts(true, true, &no_talks, None).is_ok());
    }

    /// Port-added: the state-read interval copy and total arithmetic follow
    /// `Bridge.copy`/`readTotal`, including a shrinking header front and overflow.
    #[test]
    fn port_added_copy_overlap_and_read_total_cover_partial_and_overflow_ranges() {
        let mut out = [0u8; 8];
        copy_overlap(&mut out, 10, 8, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        // source positions 10..18 are bytes 2..10 of the source
        assert_eq!(out, [2, 3, 4, 5, 6, 7, 8, 9]);
        let mut out = [0u8; 4];
        copy_overlap(&mut out, 0, 10, &[0; 12]);
        assert_eq!(out, [0; 4]);
        assert_eq!(read_total(2, &[10, 20]), Some(8 + 2 * 64 + 30));
        assert_eq!(read_total(1, &[u64::MAX]), None);
        assert_eq!(HEADER_BYTES, 64);
        assert_eq!(FRONT_MAX, 520);
        assert!(layout_ok(true, true, true, 8, 520));
        assert!(!layout_ok(true, true, true, 8, 519));
        assert!(!layout_ok(true, true, true, 9, 1024));
        assert!(!layout_ok(false, true, true, 4, 1024));
        assert!(!layout_ok(true, false, true, 4, 1024));
        assert!(!layout_ok(true, true, false, 4, 1024));
    }
}
