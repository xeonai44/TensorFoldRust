//! Hy4-flash's per-sequence and per-layer KV caches: indexed MLA+key rows (1,408 B/token/layer) and sliding rings.
//!
//! Port of `zig/src/families/hy4_flash/fp8/cache.zig` (313 lines). The host
//! geometry, ring indexing, step guards and layer-view planning are ported.
//! Device allocation (`LayerCache`, `SequenceCache` buffers, `fill`/upload) is
//! CUDA runtime and stays out; `plan_sequence_ex` mirrors `SequenceCache`'s
//! duplicate/offset planning on the host.
#![allow(non_upper_case_globals)]

use crate::fp8_config::{Attention, Config};

/// Upstream `mla_weights.zig:14  pub const latent` (512 normed latent columns).
pub const latent_cols: usize = 512;
/// Upstream `mla_weights.zig:15  pub const rope` (64 roped key columns).
pub const rope_cols: usize = 64;
/// Upstream `mla.zig:17  pub const row` (576 bf16 columns per MLA cache row).
pub const mla_cols: usize = latent_cols + rope_cols;
/// Upstream: `cache.zig:12  pub const mla_row_bytes` (1,152 B/token/layer bf16).
pub const mla_row_bytes: usize = mla_cols * 2;
/// Upstream: `cache.zig:13  pub const mla_row_fp8_bytes` (512B e4m3 + 128B bf16 k_rope + 4B fp32 scale + 12B pad).
pub const mla_row_fp8_bytes: usize = 656;
/// Upstream `index_weights.zig` `dim` (128 compressed indexer token-key columns).
pub const index_cols: usize = 128;
/// Upstream: `cache.zig:15  pub const index_row_bytes` (256 B/token/indexed-layer).
pub const index_row_bytes: usize = index_cols * 2;
/// Upstream: `cache.zig:16  pub const tail_index_rows` (rewind-safe ring of unpooled token keys).
pub const tail_index_rows: usize = 32;
/// Upstream: `cache.zig:17  pub const indexed_layer_token_bytes` (1,408 B/token/indexed-layer).
pub const indexed_layer_token_bytes: usize = mla_row_bytes + index_row_bytes;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    RingShape,
    CacheOverflow,
    RingStepTooWide,
    CacheShape,
    DuplicateLayer,
    UnallocatedLayer,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::RingShape => "RingShape",
            Error::CacheOverflow => "CacheOverflow",
            Error::RingStepTooWide => "RingStepTooWide",
            Error::CacheShape => "CacheShape",
            Error::DuplicateLayer => "DuplicateLayer",
            Error::UnallocatedLayer => "UnallocatedLayer",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// Upstream: `cache.zig:19  pub const Format`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Format {
    pub kv8: bool,
    pub tail_index_keys: bool,
    pub paged: bool,
}

/// Upstream: `cache.zig:21  pub fn mlaRowBytes`.
#[must_use]
pub fn mla_row_bytes_of(kv8: bool) -> usize {
    if kv8 { mla_row_fp8_bytes } else { mla_row_bytes }
}

/// Storage layout for the 30 sliding-window layers (`window = 512`).
///
/// Upstream: `cache.zig:25  pub const SlidingMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlidingMode {
    /// [capacity, 576] bf16
    Linear,
    /// [ring_slots, 576] bf16 (`512` for 1-token decode, `>= 511 + max_chunk` for chunked steps)
    Ring(usize),
}

/// Upstream: `cache.zig:31  pub fn indexedLayerCount`.
#[must_use]
pub fn indexed_layer_count(c: &Config) -> usize {
    c.kind[..c.layers]
        .iter()
        .filter(|k| **k == Attention::Indexed)
        .count()
}

/// Upstream: `cache.zig:39  pub fn slidingLayerCount`.
#[must_use]
pub fn sliding_layer_count(c: &Config) -> usize {
    c.kind[..c.layers]
        .iter()
        .filter(|k| **k == Attention::Sliding)
        .count()
}

/// Bytes added per token across all indexed layers (12 x 1,408 = 16,896 B/token on Hy4-flash).
///
/// Upstream: `cache.zig:48  pub fn indexedTokenBytes`.
#[must_use]
pub fn indexed_token_bytes(c: &Config) -> usize {
    indexed_layer_count(c) * 2 * (c.kv_lora + c.indexed.rope + c.index_dim)
}

/// Total bytes of all sliding layers' rings at `ring_slots` rows each (17,694,720 B at `ring_slots = 512`).
///
/// Upstream: `cache.zig:53  pub fn slidingRingBytes`.
#[must_use]
pub fn sliding_ring_bytes(c: &Config, ring_slots: usize) -> usize {
    sliding_layer_count(c) * 2 * (c.kv_lora + c.sliding.rope) * ring_slots
}

/// Smallest collision-free ring slot count for `window` when `attend` processes up to `max_step_rows` rows at once.
///
/// Upstream: `cache.zig:58  pub fn minRingSlots`.
#[must_use]
pub fn min_ring_slots(window: usize, max_step_rows: usize) -> usize {
    if max_step_rows <= 1 {
        return window;
    }
    window - 1 + max_step_rows
}

/// Upstream: `cache.zig:64  pub fn slotOf`.
#[must_use]
pub fn slot_of(pos: usize, ring: usize) -> usize {
    if ring == 0 { pos } else { pos % ring }
}

/// Cache rows of `n` consecutive positions from `first`: at most two runs of slots, the second from slot 0 of a ring.
///
/// Upstream: `mla.zig:190  pub fn runs` (delegated from `cache.zig:68  runs`).
#[must_use]
pub fn runs(first: usize, n: usize, ring: usize) -> [[usize; 2]; 2] {
    if ring == 0 {
        return [[first, n], [0, 0]];
    }
    let s0 = first % ring;
    let n0 = n.min(ring - s0);
    [[s0, n0], [0, n - n0]]
}

/// Validates that writing `[first, first + rows)` and attending from `first` fits without ring slot collisions.
///
/// Upstream: `cache.zig:72  pub fn checkStep`.
///
/// # Errors
/// `RingShape`, `CacheOverflow` or `RingStepTooWide` as upstream.
pub fn check_step(
    kind: Attention,
    capacity: usize,
    window: usize,
    ring: usize,
    first: usize,
    rows: usize,
) -> Result<(), Error> {
    if rows == 0 {
        return Ok(());
    }
    if kind == Attention::Indexed || ring == 0 {
        if ring != 0 {
            return Err(Error::RingShape);
        }
        if first + rows > capacity {
            return Err(Error::CacheOverflow);
        }
        return Ok(());
    }
    if window < 2 || ring < window || ring > capacity || rows > ring {
        return Err(Error::RingShape);
    }
    let lo = first.saturating_sub(window - 1);
    if (first + rows - 1) - lo >= ring {
        return Err(Error::RingStepTooWide);
    }
    Ok(())
}

/// Device bytes one layer's cache occupies for `capacity` tokens under `mode` and `fmt`.
///
/// Upstream: `cache.zig:86  pub fn layerBytesEx`.
///
/// # Errors
/// `CacheShape` for an out-of-range layer, zero capacity, or a geometry not
/// matching the 512/64/128 constants; `RingShape` for a ring under `window`.
pub fn layer_bytes_ex(
    c: &Config,
    layer: usize,
    capacity: usize,
    mode: SlidingMode,
    fmt: Format,
) -> Result<usize, Error> {
    if layer >= c.layers || capacity == 0 {
        return Err(Error::CacheShape);
    }
    if c.kv_lora != latent_cols || c.heads(layer).rope != rope_cols || c.index_dim != index_cols {
        return Err(Error::CacheShape);
    }
    let rb = mla_row_bytes_of(fmt.kv8);
    if c.kind[layer] == Attention::Indexed {
        if fmt.paged {
            return Ok(tail_index_rows * index_row_bytes);
        }
        let ik_rows = if fmt.tail_index_keys {
            tail_index_rows
        } else {
            capacity
        };
        return Ok(capacity * rb + ik_rows * index_row_bytes);
    }
    match mode {
        SlidingMode::Linear => Ok(capacity * rb),
        SlidingMode::Ring(slots) => {
            if slots < c.window {
                Err(Error::RingShape)
            } else {
                Ok(slots * rb)
            }
        }
    }
}

/// Upstream: `cache.zig:102  pub fn layerBytes`.
///
/// # Errors
/// See [`layer_bytes_ex`].
pub fn layer_bytes(c: &Config, layer: usize, capacity: usize, mode: SlidingMode) -> Result<usize, Error> {
    layer_bytes_ex(c, layer, capacity, mode, Format::default())
}

/// Upstream: `cache.zig:106  pub fn sequenceBytesEx`.
///
/// # Errors
/// Propagates [`layer_bytes_ex`].
pub fn sequence_bytes_ex(
    c: &Config,
    layer_ids: &[usize],
    capacity: usize,
    mode: SlidingMode,
    fmt: Format,
) -> Result<usize, Error> {
    let mut total = 0usize;
    for &l in layer_ids {
        total += layer_bytes_ex(c, l, capacity, mode, fmt)?;
    }
    Ok(total)
}

/// Device bytes across `layer_ids` (`0..c.layers` or a subset) for `capacity` tokens under `mode`.
///
/// Upstream: `cache.zig:115  pub fn sequenceBytes`.
///
/// # Errors
/// See [`layer_bytes_ex`].
pub fn sequence_bytes(
    c: &Config,
    layer_ids: &[usize],
    capacity: usize,
    mode: SlidingMode,
) -> Result<usize, Error> {
    sequence_bytes_ex(c, layer_ids, capacity, mode, Format::default())
}

/// Non-owning device pointers for one layer's cache, passed to `cuda_layer` and `cuda_mla`.
///
/// Upstream: `cache.zig:122  pub const LayerView`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerView {
    pub kind: Attention,
    pub mla: u64, // bf16 [slots, 576]
    pub index_keys: u64, // bf16 [capacity, 128] on indexed layers, 0 on sliding layers
    pub capacity: usize, // linear capacity on indexed/linear layers, ring_slots on ring layers
    pub window: usize, // c.window on sliding layers, 0 on indexed layers
    pub ring: usize, // 0 when linear, ring_slots when ring
    pub kv8: bool,
    pub tail_index_keys: bool,
    pub page_table: u64, // non-zero when indexed MLA + group_keys live in 256-token pool pages
    pub pt_stride: usize,
}

/// Upstream: `cache.zig:133  LayerView.Made`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Made {
    pub view: LayerView,
    pub bytes: usize,
}

impl LayerView {
    /// Upstream: `cache.zig:137  LayerView.ofPtrEx`.
    ///
    /// # Errors
    /// Propagates [`layer_bytes_ex`].
    pub fn of_ptr_ex(
        c: &Config,
        layer: usize,
        base: u64,
        capacity: usize,
        mode: SlidingMode,
        fmt: Format,
    ) -> Result<Made, Error> {
        let bytes = layer_bytes_ex(c, layer, capacity, mode, fmt)?;
        let rb = mla_row_bytes_of(fmt.kv8) as u64;
        if c.kind[layer] == Attention::Indexed {
            if fmt.paged {
                return Ok(Made {
                    view: LayerView {
                        kind: Attention::Indexed,
                        mla: 0,
                        index_keys: base,
                        capacity,
                        window: 0,
                        ring: 0,
                        kv8: fmt.kv8,
                        tail_index_keys: true,
                        page_table: 0,
                        pt_stride: 0,
                    },
                    bytes,
                });
            }
            let mla_bytes = capacity as u64 * rb;
            return Ok(Made {
                view: LayerView {
                    kind: Attention::Indexed,
                    mla: base,
                    index_keys: base + mla_bytes,
                    capacity,
                    window: 0,
                    ring: 0,
                    kv8: fmt.kv8,
                    tail_index_keys: fmt.tail_index_keys,
                    page_table: 0,
                    pt_stride: 0,
                },
                bytes,
            });
        }
        match mode {
            SlidingMode::Linear => Ok(Made {
                view: LayerView {
                    kind: Attention::Sliding,
                    mla: base,
                    index_keys: 0,
                    capacity,
                    window: c.window,
                    ring: 0,
                    kv8: fmt.kv8,
                    tail_index_keys: false,
                    page_table: 0,
                    pt_stride: 0,
                },
                bytes,
            }),
            SlidingMode::Ring(slots) => Ok(Made {
                view: LayerView {
                    kind: Attention::Sliding,
                    mla: base,
                    index_keys: 0,
                    capacity: slots,
                    window: c.window,
                    ring: slots,
                    kv8: fmt.kv8,
                    tail_index_keys: false,
                    page_table: 0,
                    pt_stride: 0,
                },
                bytes,
            }),
        }
    }

    /// Upstream: `cache.zig:171  LayerView.ofPtr`.
    ///
    /// # Errors
    /// See [`LayerView::of_ptr_ex`].
    pub fn of_ptr(
        c: &Config,
        layer: usize,
        base: u64,
        capacity: usize,
        mode: SlidingMode,
    ) -> Result<Made, Error> {
        Self::of_ptr_ex(c, layer, base, capacity, mode, Format::default())
    }

    /// Upstream: `cache.zig:175  LayerView.check`.
    ///
    /// # Errors
    /// Propagates [`check_step`].
    pub fn check(&self, first: usize, rows: usize) -> Result<(), Error> {
        check_step(self.kind, self.capacity, self.window, self.ring, first, rows)
    }

    /// Upstream: `cache.zig:179  LayerView.mlaRow`.
    #[must_use]
    pub fn mla_row(&self, pos: usize) -> u64 {
        self.mla + slot_of(pos, self.ring) as u64 * mla_row_bytes_of(self.kv8) as u64
    }

    /// Upstream: `cache.zig:182  LayerView.indexKeyRow`.
    #[must_use]
    pub fn index_key_row(&self, pos: usize) -> u64 {
        self.index_keys + pos as u64 * index_row_bytes as u64
    }

    /// Upstream: `cache.zig:185  LayerView.mlaRuns`.
    #[must_use]
    pub fn mla_runs(&self, first: usize, rows: usize) -> [[usize; 2]; 2] {
        runs(first, rows, self.ring)
    }
}

/// Host planning for `SequenceCache.initLayersEx`: contiguous offsets and
/// views for `layer_ids`, refusing duplicates like upstream. No device buffer
/// is allocated.
///
/// Upstream: `cache.zig:213  SequenceCache.initLayersEx` (planning half).
///
/// # Errors
/// `CacheShape` for an empty layer list; `DuplicateLayer` for a repeated
/// layer; propagates [`LayerView::of_ptr_ex`].
pub fn plan_sequence_ex(
    c: &Config,
    layer_ids: &[usize],
    base: u64,
    capacity: usize,
    mode: SlidingMode,
    fmt: Format,
) -> Result<Vec<(usize, LayerView, usize)>, Error> {
    if layer_ids.is_empty() {
        return Err(Error::CacheShape);
    }
    let total = sequence_bytes_ex(c, layer_ids, capacity, mode, fmt)?;
    let mut out = Vec::with_capacity(layer_ids.len());
    let mut seen = [false; crate::fp8_config::max_layers];
    let mut off = 0usize;
    for &l in layer_ids {
        if l < seen.len() && seen[l] {
            return Err(Error::DuplicateLayer);
        }
        if l < seen.len() {
            seen[l] = true;
        }
        let made = LayerView::of_ptr_ex(c, l, base + off as u64, capacity, mode, fmt)?;
        out.push((l, made.view, off));
        off += made.bytes;
    }
    debug_assert_eq!(off, total);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_config::{Why, parse};
    use crate::fp8_memory as memory;

    fn release() -> Config {
        let mut why = Why::default();
        parse(
            std::str::from_utf8(include_bytes!("../fixtures/fp8_config.json")).expect("utf8"),
            &mut why,
        )
        .expect("release parses")
    }

    /// Upstream: `cache.zig:258  test "cache byte geometry matches memory.zig (16,896 B/token indexed, 17,694,720 B sliding ring)"`.
    #[test]
    fn cache_byte_geometry_matches_memory() {
        let c = release();
        assert_eq!(indexed_layer_count(&c), 12);
        assert_eq!(sliding_layer_count(&c), 30);
        assert_eq!(mla_row_bytes, 1_152);
        assert_eq!(index_row_bytes, 256);
        assert_eq!(indexed_layer_token_bytes, 1_408);
        assert_eq!(indexed_token_bytes(&c), 16_896);
        assert_eq!(memory::token_bytes(&c), indexed_token_bytes(&c));
        assert_eq!(sliding_ring_bytes(&c, c.window), 30 * 512 * 1_152);
        assert_eq!(memory::ring_bytes(&c), sliding_ring_bytes(&c, c.window));

        let all: Vec<usize> = (0..c.layers).collect();
        for cap in [256usize, 2_560, 1_048_576] {
            let ring_total = sequence_bytes(&c, &all, cap, SlidingMode::Ring(c.window)).expect("ring");
            assert_eq!(cap * memory::token_bytes(&c) + memory::ring_bytes(&c), ring_total);
            let lin_total = sequence_bytes(&c, &all, cap, SlidingMode::Linear).expect("linear");
            assert_eq!(cap * (12 * 1_408 + 30 * 1_152), lin_total);
        }
    }

    /// Upstream: `cache.zig:286  test "ring slot indexing, wrap runs, and step collision guards"`.
    #[test]
    fn ring_slot_indexing_wrap_runs_and_step_collision_guards() {
        let c = release();
        let base: u64 = 0x10000;
        let idx_v = LayerView::of_ptr(&c, 0, base, 2560, SlidingMode::Ring(512))
            .expect("indexed view")
            .view;
        assert_eq!(idx_v.kind, Attention::Indexed);
        assert_eq!(idx_v.ring, 0);
        assert_eq!(idx_v.index_keys, base + 2560 * 1_152);
        assert_eq!(idx_v.mla_row(7), base + 7 * 1_152);
        assert_eq!(idx_v.index_key_row(7), base + 2560 * 1_152 + 7 * 256);
        idx_v.check(2500, 60).expect("fits");
        assert_eq!(idx_v.check(2500, 61), Err(Error::CacheOverflow));

        let ring_v = LayerView::of_ptr(&c, 2, base, 2560, SlidingMode::Ring(512))
            .expect("ring view")
            .view;
        assert_eq!(ring_v.kind, Attention::Sliding);
        assert_eq!(ring_v.ring, 512);
        assert_eq!(slot_of(512, ring_v.ring), 0);
        assert_eq!(slot_of(1023, ring_v.ring), 511);
        assert_eq!(ring_v.mla_row(515), base + 3 * 1_152);
        assert_eq!(ring_v.mla_runs(1020, 9), [[508, 4], [0, 5]]);
        ring_v.check(0, 256).expect("start");
        ring_v.check(511, 1).expect("edge");
        ring_v.check(512, 1).expect("wrap");
        ring_v.check(1_000_000, 1).expect("late");
        assert_eq!(ring_v.check(500, 64), Err(Error::RingStepTooWide));

        let wide_slots = min_ring_slots(c.window, 192);
        assert_eq!(wide_slots, 703);
        let wide_v = LayerView::of_ptr(&c, 2, base, 2560, SlidingMode::Ring(1024))
            .expect("wide ring")
            .view;
        wide_v.check(500, 192).expect("wide 500");
        wide_v.check(2368, 192).expect("wide 2368");
    }

    /// Port-added: `plan_sequence_ex` lays layers end-to-end without overlap
    /// and refuses empty or duplicate layer lists.
    #[test]
    fn port_added_sequence_plan_and_refusals() {
        let c = release();
        let ids = [0usize, 1, 2];
        let plan = plan_sequence_ex(&c, &ids, 0x1000, 512, SlidingMode::Ring(512), Format::default())
            .expect("plan");
        assert_eq!(plan.iter().map(|p| p.0).collect::<Vec<_>>(), ids);
        let total = sequence_bytes(&c, &ids, 512, SlidingMode::Ring(512)).expect("bytes");
        let last = plan.last().expect("last");
        assert_eq!(last.2 + last.1.capacity * mla_row_bytes + (if last.1.kind == Attention::Indexed { 512 * index_row_bytes } else { 0 }), total);
        assert_eq!(
            plan_sequence_ex(&c, &[], 0, 512, SlidingMode::Linear, Format::default()),
            Err(Error::CacheShape)
        );
        assert_eq!(
            plan_sequence_ex(&c, &[0, 0], 0, 512, SlidingMode::Linear, Format::default()),
            Err(Error::DuplicateLayer)
        );
        assert_eq!(
            layer_bytes(&c, c.layers, 512, SlidingMode::Linear),
            Err(Error::CacheShape)
        );
        assert_eq!(
            layer_bytes(&c, 2, 0, SlidingMode::Linear),
            Err(Error::CacheShape)
        );
        assert_eq!(
            layer_bytes(&c, 2, 512, SlidingMode::Ring(256)),
            Err(Error::RingShape)
        );
        assert_eq!(check_step(Attention::Sliding, 512, 512, 0, 0, 1), Ok(()));
        assert_eq!(check_step(Attention::Indexed, 512, 0, 8, 0, 1), Err(Error::RingShape));
    }
}
