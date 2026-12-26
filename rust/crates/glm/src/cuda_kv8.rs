//! GLM's FP8 latent-cache reference and the KV-host policy helpers.
//!
//! Port of the host-testable parts of `zig/src/families/glm/cuda_kv8_ref.zig`
//! (64 lines) and `zig/src/families/glm/cuda_kv_host.zig` (305 lines, the
//! page/economics policy, the one-shot over-slot flag, shared-page naming and
//! last-mapper election), plus the pure checks of `cuda_kv8_test.zig`. The
//! CUDA `Gather` device buffers, kernel launches, `/dev/shm` mmap and the
//! driver register calls stay runtime gaps (documented in the module doc of
//! `cuda_latent.rs` and here).

use tensorfold_core::quant::fp8;

/// The fp32 value of bf16 bits.
///
/// Upstream: `cuda_kv8_ref.zig:5  pub fn bf`.
#[must_use]
pub fn bf(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// fp32 to bf16 bits, ties to even (core's `bf16_round.bits`).
///
/// Upstream: `cuda_kv8_ref.zig:8  pub const bfBits`.
#[must_use]
pub fn bf_bits(x: f32) -> u16 {
    tensorfold_core::bf16_round::bits(x)
}

/// One e4m3 code of `x` as the GPU's FP8 conversion rounds it.
///
/// Upstream: `cuda_kv8_ref.zig:9  pub fn code`.
#[must_use]
pub fn code(x: f32) -> u8 {
    let sign = ((x.to_bits() >> 24) & 0x80) as u8;
    let v = (fp8::to_e4m3(f64::from(x)) as f32).abs();
    let b = v.to_bits();
    let mag = if v < 0.015_625 {
        (v * 512.0) as u8
    } else {
        ((((b >> 23) - 120) << 3) | ((b >> 20) & 7)) as u8
    };
    sign | mag
}

/// Decode an e4m3 code and scale it, rounded to bf16 bits.
///
/// Upstream: `cuda_kv8_ref.zig:17  pub fn decoded`.
#[must_use]
pub fn decoded(bits: u8, scale: f32) -> u16 {
    let value = fp8::e4m3(bits) as f32;
    bf_bits(value * scale)
}

/// Why the CPU pack reference refused a row.
///
/// Upstream: `cuda_kv8_ref.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackError {
    BadRow,
    NonFiniteRow,
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PackError::BadRow => "BadRow",
            PackError::NonFiniteRow => "NonFiniteRow",
        })
    }
}

impl std::error::Error for PackError {}

/// Pack a row of bf16 bits into e4m3 codes with one row scale (the CPU
/// reference for synthetic device gates, never an inference implementation).
///
/// Upstream: `cuda_kv8_ref.zig:21  pub fn pack`.
///
/// # Errors
/// [`PackError::BadRow`] for an empty row or a length mismatch,
/// [`PackError::NonFiniteRow`] for a NaN/infinite bf16 input.
pub fn pack(row: &[u16], out: &mut [u8]) -> Result<f32, PackError> {
    if row.is_empty() || row.len() != out.len() {
        return Err(PackError::BadRow);
    }
    let mut amax: f32 = 0.0;
    for &x in row {
        let v = bf(x);
        if !v.is_finite() {
            return Err(PackError::NonFiniteRow);
        }
        amax = amax.max(v.abs());
    }
    let mut inv: f32 = if amax > 0.0 { 448.0 / amax } else { 1.0 };
    let mut scale: f32 = if amax > 0.0 { amax / 448.0 } else { 1.0 };
    if scale < f32::from_bits(0x0080_0000) {
        scale = f32::from_bits(0x0080_0000);
        inv = 1.0 / scale;
    }
    for (&x, slot) in row.iter().zip(out.iter_mut()) {
        *slot = code(bf(x) * inv);
    }
    Ok(scale)
}

/// Rows a KV page holds (`cuda_kv_host.zig:64 page_rows`).
pub const PAGE_ROWS: u64 = 512;
/// The row cache's layers (`cuda_kv_host.zig:65 layers`).
pub const LAYERS: usize = 16;
/// Rows a layer (`cuda_kv_host.zig:66 cache_rows`).
pub const CACHE_ROWS: usize = 8192;
/// The largest call that uses the row cache (`cuda_kv_host.zig:67 cached_call`).
pub const CACHED_CALL: usize = 16;

/// Why a KV-host operation refused.
///
/// Upstream: `cuda_kv_host.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvHostError {
    GlmKvHostSlots,
    SharedMemoryUnavailable,
}

impl std::fmt::Display for KvHostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            KvHostError::GlmKvHostSlots => "GlmKvHostSlots",
            KvHostError::SharedMemoryUnavailable => "SharedMemoryUnavailable",
        })
    }
}

impl std::error::Error for KvHostError {}

/// An exact-one switch through the profile registry, which is the one reader
/// of a registered name (upstream's `enabled`, injected here).
#[must_use]
pub fn enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

/// TF_GLM_KV_HOST=1: the DSA layers' latent rows on pinned host pages.
///
/// Upstream: `cuda_kv_host.zig:7  pub fn onHost`.
#[must_use]
pub fn on_host() -> bool {
    enabled(std::env::var("TF_GLM_KV_HOST").ok().as_deref())
}

/// TF_GLM_KV_HOST_SHARED=1: the ranks on this host share one copy of the pages.
///
/// Upstream: `cuda_kv_host.zig:12  pub fn shared`.
#[must_use]
pub fn shared() -> bool {
    enabled(std::env::var("TF_GLM_KV_HOST_SHARED").ok().as_deref())
}

/// Host pages of `page` bytes for a `capacity`-row window: `gib` GiB of them,
/// else one full window and 16.
///
/// Upstream: `cuda_kv_host.zig:22  fn pagesOf`.
#[must_use]
pub fn pages_of(gib: Option<f64>, page: u64, capacity: usize) -> usize {
    let Some(g) = gib else {
        return capacity.div_ceil(PAGE_ROWS as usize) + 16;
    };
    (g * (1u64 << 30) as f64 / page as f64) as usize
}

/// TF_GLM_KV_HOST_GIB's host pages, else one full window's (injectable env
/// text; malformed text is treated as unset, as upstream's `catch null`).
///
/// Upstream: `cuda_kv_host.zig:29  pub fn hostPages`.
#[must_use]
pub fn host_pages_with(gib_text: Option<&str>, page: u64, capacity: usize) -> usize {
    let gib = gib_text.and_then(|t| t.parse::<f64>().ok());
    pages_of(gib, page, capacity)
}

/// [`host_pages_with`] over the process environment.
#[must_use]
pub fn host_pages(page: u64, capacity: usize) -> usize {
    let text = std::env::var("TF_GLM_KV_HOST_GIB").ok();
    host_pages_with(text.as_deref(), page, capacity)
}

/// The plan's `pages`, held to the host pages when the pages are in host
/// memory (injectable `on_host` and GiB text).
///
/// Upstream: `cuda_kv_host.zig:35  pub fn pagesFor`.
#[must_use]
pub fn pages_for_with(
    on_host: bool,
    gib_text: Option<&str>,
    page: u64,
    capacity: usize,
    pages: usize,
) -> usize {
    if !on_host {
        return pages;
    }
    pages.min(host_pages_with(gib_text, page, capacity))
}

/// [`pages_for_with`] over the process environment.
#[must_use]
pub fn pages_for(page: u64, capacity: usize, pages: usize) -> usize {
    let gib = std::env::var("TF_GLM_KV_HOST_GIB").ok();
    pages_for_with(on_host(), gib.as_deref(), page, capacity, pages)
}

/// Whether mark flagged a call past the slots since the last look; the flag is
/// cleared for the next.
///
/// Upstream: `cuda_kv_host.zig:53  fn taken`.
pub fn taken(flag: &mut i32) -> bool {
    if *flag == 0 {
        return false;
    }
    *flag = 0;
    true
}

/// The shared pages' file for an NCCL id (`host:port`), the same name on every
/// rank.
///
/// Upstream: `cuda_kv_host.zig:237  fn shmName`.
///
/// # Errors
/// [`KvHostError::SharedMemoryUnavailable`] for a name too long for the
/// 96-byte path buffer.
pub fn shm_name(id: &str) -> Result<String, KvHostError> {
    let mut name = format!("/dev/shm/tf-glm-kv-{id}");
    if name.len() >= 96 {
        return Err(KvHostError::SharedMemoryUnavailable);
    }
    let prefix = "/dev/shm/".len();
    let tail: String = name[prefix..]
        .chars()
        .map(|c| if c == ':' || c == '/' { '-' } else { c })
        .collect();
    name.truncate(prefix);
    name.push_str(&tail);
    Ok(name)
}

/// The shared file's tail past the pages: a count of the ranks that have
/// mapped it.
pub const MARK_BYTES: usize = 4096;

/// Counts this rank's mapping; true for the last of `world` ranks, which takes
/// the file's name away.
///
/// Upstream: `cuda_kv_host.zig:264  fn lastToMap`.
pub fn last_to_map(count: &mut u32, world: usize) -> bool {
    *count += 1;
    u64::from(*count) == world as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_latent::{cache_bytes, LatentError};
    use crate::cuda_ranks::{self, Field, Fingerprint, Settings};

    #[test]
    fn glm_fp8_kv_reference_handles_every_finite_bf16_magnitude_and_round_even_ties() {
        // upstream cuda_kv8_test.zig:12 (cuda_kv8_ref.zig:31)
        assert_eq!(0x38, code(1.0625));
        assert_eq!(0x3a, code(1.1875));
        assert_eq!(0x80, code(-0.0));
        for raw in 0..65536u32 {
            let bits = raw as u16;
            if !bf(bits).is_finite() {
                continue;
            }
            let mut q = [0u8; 1];
            let scale = pack(&[bits], &mut q).unwrap();
            assert!(scale.is_finite() && scale > 0.0);
            assert!(bf(decoded(q[0], scale)).is_finite());
        }
        let mut q = [0u8; 1];
        assert_eq!(
            Err(PackError::NonFiniteRow),
            pack(&[0x7fc0], &mut q)
        );
    }

    #[test]
    fn glm_fp8_kv_bfbits_is_cores_bits_0xffffffff_gives_a_nan_other_words_the_plain_copy_s_bits() {
        // upstream cuda_kv8_test.zig:30 (cuda_kv8_ref.zig:45)
        assert!(bf(bf_bits(f32::from_bits(0xffff_ffff))).is_nan());
        // deterministic word stream in place of Zig's DefaultPrng (port-added
        // adaptation: the property checked is the same for every word)
        let mut state: u32 = 1863;
        for i in 0..(1u32 << 19) {
            let lo = [0x7fffu32, 0x8000, 0x8001, 0xffff];
            let w: u32 = if i < (1 << 18) {
                (i >> 2) << 16 | lo[(i & 3) as usize]
            } else {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state
            };
            let v = f32::from_bits(w);
            if v.is_nan() {
                assert!(bf(bf_bits(v)).is_nan());
            } else {
                let want = ((w.wrapping_add(0x7fff).wrapping_add((w >> 16) & 1)) >> 16) as u16;
                assert_eq!(want, bf_bits(v));
            }
        }
    }

    #[test]
    fn glm_fp8_kv_the_mode_is_explicit_on_native_options_and_all_ranks_agree_before_allocating_weights() {
        // upstream cuda_kv8_test.zig:83 (adapted: the port's ranks take
        // Settings and Fingerprint; native.Options is not yet ported)
        assert!(!Settings::default().kv8);
        let h = [0u8; 32];
        let mut all = [
            Fingerprint::of(2, 0, Settings::default(), 8192, true, h, h, h),
            Fingerprint::of(2, 1, Settings::default(), 8192, true, h, h, h),
        ];
        assert_eq!(None, cuda_ranks::mismatch(&all));
        let kv8 = Settings {
            kv8: true,
            ..Settings::default()
        };
        all[1] = Fingerprint::of(2, 1, kv8, 8192, true, h, h, h);
        let different = cuda_ranks::mismatch(&all).expect("ExpectedPrecisionMismatch");
        assert_eq!(Field::Kv8, different.field);
        all[0] = Fingerprint::of(2, 0, kv8, 8192, true, h, h, h);
        assert_eq!(None, cuda_ranks::mismatch(&all));
    }

    #[test]
    fn glm_fp8_kv_byte_counts_reject_overflow_and_unsupported_latent_widths() {
        // upstream cuda_kv8_test.zig:99
        assert_eq!(Ok(516), cache_bytes(1, 512, true));
        assert_eq!(Ok(1024), cache_bytes(1, 512, false));
        assert_eq!(Err(LatentError::LatentShape), cache_bytes(1, 256, true));
        assert_eq!(
            Err(LatentError::Overflow),
            cache_bytes(usize::MAX, 512, true)
        );
    }

    #[test]
    fn kv_host_pages_one_full_window_and_16_by_default_tf_glm_kv_host_gibs_worth_when_set() {
        // upstream cuda_kv_host.zig:277
        let page: u64 = 13_056 * PAGE_ROWS;
        assert_eq!(2048 + 16, pages_of(None, page, 1 << 20));
        assert_eq!(1 + 16, pages_of(None, page, 300));
        assert_eq!(2088, pages_of(Some(13.0), page, 1 << 20));
        assert_eq!(0, pages_of(Some(0.0), page, 1 << 20));
        // the injectable policy seams
        assert_eq!(2088, pages_for_with(true, Some("13"), page, 1 << 20, 9999));
        assert_eq!(9999, pages_for_with(false, Some("13"), page, 1 << 20, 9999));
        assert_eq!(2048 + 16, pages_for_with(true, None, page, 1 << 20, 9999));
        assert_eq!(
            pages_of(None, page, 1 << 20),
            host_pages_with(Some("nope"), page, 1 << 20)
        );
    }

    #[test]
    fn kv_host_slots_marks_flag_is_seen_once_then_cleared_for_the_next_call() {
        // upstream cuda_kv_host.zig:285
        let mut flag: i32 = 0;
        assert!(!taken(&mut flag));
        flag = 1;
        assert!(taken(&mut flag));
        assert_eq!(0, flag);
        assert!(!taken(&mut flag));
    }

    #[test]
    fn kv_host_shared_pages_the_last_of_the_ranks_to_map_the_file_takes_its_name_away() {
        // upstream cuda_kv_host.zig:294
        let mut count: u32 = 0;
        assert!(!last_to_map(&mut count, 2));
        assert!(last_to_map(&mut count, 2));
        count = 0;
        assert!(last_to_map(&mut count, 1));
        count = 0;
        for _ in 0..2 {
            assert!(!last_to_map(&mut count, 3));
        }
        assert!(last_to_map(&mut count, 3));
    }

    #[test]
    fn kv_host_shared_pages_one_file_name_per_nccl_id_with_no_separators_past_dev_shm() {
        // upstream cuda_kv_host.zig:303
        assert_eq!(
            "/dev/shm/tf-glm-kv-127.0.0.1-29583",
            shm_name("127.0.0.1:29583").unwrap()
        );
        assert_eq!("/dev/shm/tf-glm-kv-a-b-1", shm_name("a/b:1").unwrap());
        let long = "x".repeat(90);
        assert_eq!(
            Err(KvHostError::SharedMemoryUnavailable),
            shm_name(&long)
        );
        assert!(enabled(Some("1")) && !enabled(Some("true")) && !enabled(None));
    }
}
