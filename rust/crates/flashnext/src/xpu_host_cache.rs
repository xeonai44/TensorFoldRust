//! Host-RAM prompt-cache snapshot slab planning for `XPU_HOST_CACHE=1`
//! (`zig/src/families/flashnext/xpu_host_cache.zig:1-107`).
//!
//! The host half of the module: a 64-byte-aligned sequential slab layout,
//! its page-aligned total, prompt-cache budget resolution and save chunk
//! math. The pinned 32 MiB staging buffer, Level Zero copies and the
//! save/restore of device state stay with the XPU runtime.

use crate::xpu_engine::{GDN_TAPS, HEAD_DIM, INDEX_DIM, PLE_TAIL_N, TpShape};

/// One range of a snapshot slab (`xpu_host_cache.zig:14 SlabPart`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabPart {
    pub offset: usize,
    pub len: usize,
}

/// Sequential 64-byte-aligned allocator over a contiguous snapshot slab
/// (`xpu_host_cache.zig:17 SlabCursor`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabCursor {
    pub pos: usize,
}

impl SlabCursor {
    pub fn take(&mut self, len: usize) -> usize {
        let at = (self.pos + 63) & !63;
        self.pos = at + len;
        at
    }

    pub fn total(&self) -> usize {
        (self.pos + 4095) & !4095
    }
}

/// Emit every rank's snapshot byte ranges in exact save/restore order and
/// return the part count (`xpu_host_cache.zig:32 slabParts`).
pub fn slab_parts(shp: TpShape, tp: usize, has_mtp: bool, at: u32, out: &mut [SlabPart]) -> usize {
    let conv_b = (GDN_TAPS - 1) * shp.gdn_conv * 2;
    let st_b = shp.nv * 128 * 128 * 4;
    let kv_b = at as usize * shp.nkv * HEAD_DIM * 2;
    let ik_b = at as usize * INDEX_DIM * 2;
    let pl_b = (at as usize).div_ceil(4) * INDEX_DIM * 2;
    let wide = shp.model.wide() as usize;
    let ple_b = PLE_TAIL_N * wide * 2;
    let last_b = wide * 2;
    let mut cur = SlabCursor::default();
    let mut n = 0usize;
    for _ in 0..tp {
        for _ in 0..shp.model.linear() {
            out[n] = SlabPart {
                offset: cur.take(conv_b),
                len: conv_b,
            };
            n += 1;
            out[n] = SlabPart {
                offset: cur.take(st_b),
                len: st_b,
            };
            n += 1;
        }
        for _ in 0..shp.model.attention() {
            out[n] = SlabPart {
                offset: cur.take(kv_b),
                len: kv_b,
            };
            n += 1;
            out[n] = SlabPart {
                offset: cur.take(kv_b),
                len: kv_b,
            };
            n += 1;
            out[n] = SlabPart {
                offset: cur.take(ik_b),
                len: ik_b,
            };
            n += 1;
            out[n] = SlabPart {
                offset: cur.take(pl_b),
                len: pl_b,
            };
            n += 1;
        }
        out[n] = SlabPart {
            offset: cur.take(ple_b),
            len: ple_b,
        };
        n += 1;
        out[n] = SlabPart {
            offset: cur.take(last_b),
            len: last_b,
        };
        n += 1;
        if has_mtp {
            out[n] = SlabPart {
                offset: cur.take(kv_b),
                len: kv_b,
            };
            n += 1;
            out[n] = SlabPart {
                offset: cur.take(kv_b),
                len: kv_b,
            };
            n += 1;
            out[n] = SlabPart {
                offset: cur.take(ik_b),
                len: ik_b,
            };
            n += 1;
            out[n] = SlabPart {
                offset: cur.take(pl_b),
                len: pl_b,
            };
            n += 1;
        }
    }
    n
}

/// Page-aligned total host-RAM slab size in bytes for one snapshot at `at`
/// tokens (`xpu_host_cache.zig:78 slabLayout`).
pub fn slab_layout(shp: TpShape, tp: usize, has_mtp: bool, at: u32) -> usize {
    let mut parts = [SlabPart::default(); 1024];
    let n = slab_parts(shp, tp, has_mtp, at, &mut parts);
    let end = if n > 0 {
        parts[n - 1].offset + parts[n - 1].len
    } else {
        0
    };
    (end + 4095) & !4095
}

/// Resolve the prompt-cache byte budget: host mode uses `want_cache`
/// directly, VRAM mode clamps to free device RAM
/// (`xpu_host_cache.zig:86 resolveCacheBudget`).
pub fn resolve_cache_budget(
    host_cache: bool,
    snapshots: bool,
    want_cache: u64,
    left_after_streams: u64,
    margin: u64,
    tp: usize,
) -> u64 {
    if !snapshots {
        return 0;
    }
    if host_cache {
        return want_cache;
    }
    if left_after_streams <= margin {
        return 0;
    }
    want_cache.min(left_after_streams - margin) * tp as u64
}

/// One DMA chunk of a save (`xpu_host_cache.zig:93 SaveChunk`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaveChunk {
    pub off: usize,
    pub len: usize,
}

/// Pure chunk math for streaming `n` bytes through a staging buffer of
/// `staging_len` bytes (`xpu_host_cache.zig:96 saveChunks`).
pub fn save_chunks(n: usize, staging_len: usize, out: &mut [SaveChunk]) -> usize {
    assert!(staging_len > 0);
    let mut count = 0usize;
    let mut done = 0usize;
    while done < n {
        let len = staging_len.min(n - done);
        out[count] = SaveChunk { off: done, len };
        count += 1;
        done += len;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu_engine::geometry::{self, Shape};

    fn expected_sum(shp: TpShape, tp: usize, has_mtp: bool, at: u32) -> u64 {
        let conv_b = (GDN_TAPS as u64 - 1) * shp.gdn_conv as u64 * 2;
        let st_b = shp.nv as u64 * 128 * 128 * 4;
        let kv_b = at as u64 * shp.nkv as u64 * HEAD_DIM as u64 * 2;
        let ik_b = at as u64 * INDEX_DIM as u64 * 2;
        let pl_b = (at as u64).div_ceil(4) * INDEX_DIM as u64 * 2;
        let attn_total = shp.model.attention() as u64 + u64::from(has_mtp);
        let per_rank = shp.model.linear() as u64 * (conv_b + st_b)
            + attn_total * (2 * kv_b + ik_b + pl_b)
            + (PLE_TAIL_N as u64 + 1) * shp.model.wide() as u64 * 2;
        per_rank * tp as u64
    }

    #[test]
    fn host_slab_layout_is_aligned_non_overlapping_and_exact_across_125b_and_35b_shapes() {
        let shapes: [Shape; 2] = [geometry::FLASH_NEXT, geometry::QWEN4_FP8];
        for model in shapes {
            for tp in [1usize, 2, 4] {
                if model.fp8 && tp == 1 {
                    continue;
                }
                let shp = TpShape::for_model(model, tp).unwrap();
                for has_mtp in [false, true] {
                    for at in [0u32, 1, 3, 4, 1024, 65536] {
                        let mut parts = [SlabPart::default(); 1024];
                        let n = slab_parts(shp, tp, has_mtp, at, &mut parts);
                        assert!(n > 0);
                        let mut cursor = 0usize;
                        let mut sum = 0u64;
                        for p in &parts[..n] {
                            assert_eq!(0, p.offset % 64);
                            assert!(p.offset >= cursor);
                            cursor = p.offset + p.len;
                            sum += p.len as u64;
                        }
                        let layout = slab_layout(shp, tp, has_mtp, at);
                        assert_eq!((cursor + 4095) & !4095, layout);
                        assert_eq!(0, layout % 4096);
                        assert_eq!(expected_sum(shp, tp, has_mtp, at), sum);
                        assert!(layout as u64 >= sum);
                    }
                }
            }
        }
    }

    #[test]
    fn host_slab_round_trip_preserves_exact_bytes_across_every_part() {
        let shp = TpShape::for_model(geometry::QWEN4_FP8, 2).unwrap();
        let total = slab_layout(shp, 2, true, 17);
        let mut slab = vec![0u8; total];
        let mut parts = [SlabPart::default(); 1024];
        let n = slab_parts(shp, 2, true, 17, &mut parts);
        for (idx, p) in parts[..n].iter().enumerate() {
            let tag = (idx * 31 + 7) as u8;
            slab[p.offset..p.offset + p.len].fill(tag);
        }
        for (idx, p) in parts[..n].iter().enumerate() {
            let tag = (idx * 31 + 7) as u8;
            for &b in &slab[p.offset..p.offset + p.len] {
                assert_eq!(tag, b);
            }
        }
    }

    #[test]
    fn resolve_cache_budget_host_mode_ignores_vram_clamp_and_vram_mode_preserves_legacy_clamp() {
        let gib: u64 = 1 << 30;
        assert_eq!(
            0,
            resolve_cache_budget(true, false, 16 * gib, 0, 2 * gib, 1)
        );
        assert_eq!(
            0,
            resolve_cache_budget(false, false, 16 * gib, 20 * gib, 2 * gib, 2)
        );
        assert_eq!(
            16 * gib,
            resolve_cache_budget(true, true, 16 * gib, 0, 2 * gib, 1)
        );
        assert_eq!(
            16 * gib,
            resolve_cache_budget(true, true, 16 * gib, gib, 2 * gib, 4)
        );
        assert_eq!(
            0,
            resolve_cache_budget(false, true, 8 * gib, 2 * gib, 2 * gib, 2)
        );
        assert_eq!(
            6 * gib,
            resolve_cache_budget(false, true, 8 * gib, 5 * gib, 2 * gib, 2)
        );
        assert_eq!(
            16 * gib,
            resolve_cache_budget(false, true, 8 * gib, 14 * gib, 2 * gib, 2)
        );
    }

    #[test]
    fn save_chunks_covers_zero_small_aligned_and_oversized_transfers() {
        let mut out = [SaveChunk::default(); 16];
        assert_eq!(0, save_chunks(0, 32, &mut out));
        assert_eq!(1, save_chunks(17, 32, &mut out));
        assert_eq!(SaveChunk { off: 0, len: 17 }, out[0]);
        assert_eq!(3, save_chunks(96, 32, &mut out));
        assert_eq!(SaveChunk { off: 64, len: 32 }, out[2]);
        let n = save_chunks(100, 32, &mut out);
        assert_eq!(4, n);
        assert_eq!(SaveChunk { off: 96, len: 4 }, out[3]);
    }
}
