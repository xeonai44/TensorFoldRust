//! Host layout side of Qwen3.5's Folded Memory Weights v3 adapter: the
//! architecture spec the memory backend reads, and the copies between a
//! `RawState` and the cache's per-layer layout.
//!
//! Port of `zig/src/families/qwen3_5/memory_adapter.zig` (206 lines): `archSpec`
//! (`:36-54`), `loadRawIntoCache` (`:101-125`) and `copyCacheSliceToRaw`
//! (`:127-149`), over the already-ported `tensorfold_living::memory::types`
//! records (`ArchSpec`, `RawState`).
//!
//! Labelled adaptations: the device `state.Cache` is mirrored on the host as
//! [`HostCache`] with `Vec<u8>` recurrence/conv bytes (encoded little-endian)
//! and `Vec<u16>` KV rows in the same `[kv_heads, capacity, head_dim]` layout;
//! upstream's `std.debug.assert`s become [`Error::RawTooLong`] /
//! [`Error::LayoutMismatch`] refusals. The Metal buffer allocation in `init`
//! (`:17`), `extractHiddenFn` (`:71`), `compileStateFn` (`:151`), `buildSnapFn`
//! (`:177`) and `dropSnapFn` (`:202`) run forward/snapshot/upload device work
//! and stay unported device gaps.

use crate::config;
use crate::state::{CONV_BYTES, DELTA_BYTES};
use tensorfold_living::memory::types::{ArchSpec, Family, RawState};

/// The attention layers one page/cache holds (`state.zig:14 layers / 4`).
pub const ATTENTION_LAYERS: usize = config::LAYERS / 4;

/// Why a host layout copy refused (upstream's debug asserts made explicit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The raw state's length is past the cache's capacity (`memory_adapter.zig:103`).
    RawTooLong,
    /// A buffer or slice does not match the Qwen3.5 state geometry.
    LayoutMismatch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::RawTooLong => f.write_str("RawTooLong"),
            Error::LayoutMismatch => f.write_str("LayoutMismatch"),
        }
    }
}

impl std::error::Error for Error {}

/// The adapter's architecture spec (`memory_adapter.zig:36-54 archSpec`) over
/// the pinned Qwen3.5-2B geometry.
#[must_use]
pub fn arch_spec() -> ArchSpec {
    ArchSpec {
        family: Family::Qwen35,
        hidden: config::HIDDEN,
        num_layers: config::LAYERS,
        layer_lex: 1,
        layer_sem: (2 * config::LAYERS) / 3,        // layer 16
        num_attn: ATTENTION_LAYERS,                 // 6
        kv_heads: config::KV_HEADS,                 // 2
        head_dim: config::HEAD_DIM,                 // 256
        rotary_dim: config::ROTARY_DIM,             // 64
        rope_theta: f64::from(config::THETA),       // 10_000_000.0
        num_rec: config::LAYERS - ATTENTION_LAYERS, // 18
        rec_heads: config::LINEAR_HEADS,            // 16
        rec_rows: config::LINEAR_DIM,               // 128
        rec_cols: config::LINEAR_DIM,               // 128
        conv_elems: (config::CONV_TAPS - 1) * config::CONV_DIM, // 3 * 6144
    }
}

/// One layer block of the host cache (upstream `state.Block`'s `.delta` /
/// `.attention` variants).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostBlock {
    Delta { recurrence: Vec<u8>, conv: Vec<u8> },
    Attention { keys: Vec<u16>, values: Vec<u16> },
}

/// Host mirror of `state.Cache`'s layout fields: capacity, committed length,
/// the presence of a recorded last row, and the layer blocks in model order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostCache {
    pub capacity: usize,
    pub len: usize,
    pub has_last: bool,
    pub blocks: Vec<HostBlock>,
}

impl HostCache {
    /// A zeroed cache of `capacity` rows in the pinned geometry
    /// (`state.zig:41 init`'s block layout).
    #[must_use]
    pub fn new(capacity: usize) -> HostCache {
        let mut blocks = Vec::with_capacity(config::LAYERS);
        for i in 0..config::LAYERS {
            if config::linear(i) {
                blocks.push(HostBlock::Delta {
                    recurrence: vec![0u8; DELTA_BYTES],
                    conv: vec![0u8; CONV_BYTES],
                });
            } else {
                let elems = config::KV_HEADS * capacity * config::HEAD_DIM;
                blocks.push(HostBlock::Attention {
                    keys: vec![0u16; elems],
                    values: vec![0u16; elems],
                });
            }
        }
        HostCache {
            capacity,
            len: 0,
            has_last: false,
            blocks,
        }
    }
}

fn check_raw(raw: &RawState, len: usize) -> Result<(), Error> {
    let rec_layers = config::LAYERS - ATTENTION_LAYERS;
    let rec_elems = DELTA_BYTES / std::mem::size_of::<f32>();
    let conv_elems = CONV_BYTES / std::mem::size_of::<u16>();
    let kv_elems = config::KV_HEADS * len * config::HEAD_DIM;
    if raw.len as usize != len
        || raw.rec_state.len() != rec_layers
        || raw.rec_conv.len() != rec_layers
        || raw.kv_k.len() != ATTENTION_LAYERS
        || raw.kv_v.len() != ATTENTION_LAYERS
        || raw.rec_state.iter().any(|v| v.len() != rec_elems)
        || raw.rec_conv.iter().any(|v| v.len() != conv_elems)
        || raw.kv_k.iter().any(|v| v.len() != kv_elems)
        || raw.kv_v.iter().any(|v| v.len() != kv_elems)
    {
        return Err(Error::LayoutMismatch);
    }
    Ok(())
}

/// Load a raw state into the cache's blocks, clearing `last` and setting the
/// committed length (`memory_adapter.zig:101 loadRawIntoCache`): recurrence and
/// conv are copied whole, KV rows head-major `[kv_heads, capacity, head_dim]`
/// for the first `len` rows.
///
/// # Errors
/// [`Error::RawTooLong`] past the cache's capacity, or
/// [`Error::LayoutMismatch`] for a state/cache of another geometry.
pub fn load_raw_into_cache(cache: &mut HostCache, src: &RawState) -> Result<(), Error> {
    let len = src.len as usize;
    if len > cache.capacity {
        return Err(Error::RawTooLong);
    }
    check_raw(src, len)?;
    if cache.blocks.len() != config::LAYERS {
        return Err(Error::LayoutMismatch);
    }
    let mut r_idx = 0usize;
    let mut a_idx = 0usize;
    for block in &mut cache.blocks {
        match block {
            HostBlock::Delta { recurrence, conv } => {
                if r_idx >= src.rec_state.len()
                    || recurrence.len() != DELTA_BYTES
                    || conv.len() != CONV_BYTES
                {
                    return Err(Error::LayoutMismatch);
                }
                for (dst, value) in recurrence.chunks_exact_mut(4).zip(&src.rec_state[r_idx]) {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
                for (dst, value) in conv.chunks_exact_mut(2).zip(&src.rec_conv[r_idx]) {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
                r_idx += 1;
            }
            HostBlock::Attention { keys, values } => {
                let elems = config::KV_HEADS * cache.capacity * config::HEAD_DIM;
                if a_idx >= src.kv_k.len() || keys.len() != elems || values.len() != elems {
                    return Err(Error::LayoutMismatch);
                }
                let row_elems = len * config::HEAD_DIM;
                for h in 0..config::KV_HEADS {
                    let dst = h * cache.capacity * config::HEAD_DIM;
                    let src_off = h * row_elems;
                    keys[dst..dst + row_elems]
                        .copy_from_slice(&src.kv_k[a_idx][src_off..src_off + row_elems]);
                    values[dst..dst + row_elems]
                        .copy_from_slice(&src.kv_v[a_idx][src_off..src_off + row_elems]);
                }
                a_idx += 1;
            }
        }
    }
    if r_idx != src.rec_state.len() || a_idx != src.kv_k.len() {
        return Err(Error::LayoutMismatch);
    }
    cache.len = len;
    cache.has_last = false;
    Ok(())
}

/// Copy `len` rows from `start` in the cache back into a raw state of that
/// length (`memory_adapter.zig:127 copyCacheSliceToRaw`): recurrence and conv
/// whole, KV rows `[start, start + len)` per head.
///
/// # Errors
/// [`Error::LayoutMismatch`] when the slice or either side's geometry does not
/// match.
pub fn copy_cache_slice_to_raw(
    cache: &HostCache,
    start: usize,
    len: usize,
    dst: &mut RawState,
) -> Result<(), Error> {
    if start.checked_add(len).is_none_or(|end| end > cache.len) {
        return Err(Error::LayoutMismatch);
    }
    check_raw(dst, len)?;
    if cache.blocks.len() != config::LAYERS {
        return Err(Error::LayoutMismatch);
    }
    let mut r_idx = 0usize;
    let mut a_idx = 0usize;
    for block in &cache.blocks {
        match block {
            HostBlock::Delta { recurrence, conv } => {
                if r_idx >= dst.rec_state.len()
                    || recurrence.len() != DELTA_BYTES
                    || conv.len() != CONV_BYTES
                {
                    return Err(Error::LayoutMismatch);
                }
                for (src_word, value) in recurrence
                    .chunks_exact(4)
                    .zip(dst.rec_state[r_idx].iter_mut())
                {
                    let word: [u8; 4] = src_word.try_into().map_err(|_| Error::LayoutMismatch)?;
                    *value = f32::from_le_bytes(word);
                }
                for (src_half, value) in conv.chunks_exact(2).zip(dst.rec_conv[r_idx].iter_mut()) {
                    let half: [u8; 2] = src_half.try_into().map_err(|_| Error::LayoutMismatch)?;
                    *value = u16::from_le_bytes(half);
                }
                r_idx += 1;
            }
            HostBlock::Attention { keys, values } => {
                let elems = config::KV_HEADS * cache.capacity * config::HEAD_DIM;
                if a_idx >= dst.kv_k.len() || keys.len() != elems || values.len() != elems {
                    return Err(Error::LayoutMismatch);
                }
                let row_elems = len * config::HEAD_DIM;
                for h in 0..config::KV_HEADS {
                    let src = (h * cache.capacity + start) * config::HEAD_DIM;
                    let dst_off = h * row_elems;
                    dst.kv_k[a_idx][dst_off..dst_off + row_elems]
                        .copy_from_slice(&keys[src..src + row_elems]);
                    dst.kv_v[a_idx][dst_off..dst_off + row_elems]
                        .copy_from_slice(&values[src..src + row_elems]);
                }
                a_idx += 1;
            }
        }
    }
    if r_idx != dst.rec_state.len() || a_idx != dst.kv_k.len() {
        return Err(Error::LayoutMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the architecture spec copies the pinned Qwen3.5-2B geometry
    /// into the living memory record (`memory_adapter.zig:36-54`).
    #[test]
    fn arch_spec_pins_qwen35_geometry() {
        let a = arch_spec();
        assert_eq!(a.family, Family::Qwen35);
        assert_eq!(a.hidden, 2048);
        assert_eq!(a.num_layers, 24);
        assert_eq!(a.layer_lex, 1);
        assert_eq!(a.layer_sem, 16);
        assert_eq!(a.num_attn, 6);
        assert_eq!(a.kv_heads, 2);
        assert_eq!(a.head_dim, 256);
        assert_eq!(a.rotary_dim, 64);
        assert_eq!(a.rope_theta, 10_000_000.0);
        assert_eq!(a.num_rec, 18);
        assert_eq!(a.rec_heads, 16);
        assert_eq!(a.rec_rows, 128);
        assert_eq!(a.rec_cols, 128);
        assert_eq!(a.conv_elems, 3 * 6144);
        assert_eq!(
            a.signature(),
            "qwen3_5;h2048;l24;x1;s16;a6;kv2;hd256;r64;t416312d000000000;n18;rh16;rr128;rc128;c18432"
        );
        // the layout sizes line up with RawState's constructors
        assert_eq!(a.rec_state_elems() * 4, DELTA_BYTES);
        assert_eq!(a.conv_elems * 2, CONV_BYTES);
        assert_eq!(a.kv_layer_elems(7), config::KV_HEADS * 7 * config::HEAD_DIM);
    }

    fn sample_raw(len: usize) -> RawState {
        let mut raw = RawState::new(arch_spec(), len as u32);
        for (r, layer) in raw.rec_state.iter_mut().enumerate() {
            for (i, v) in layer.iter_mut().enumerate() {
                *v = (r * 131 + i) as f32 * 0.25 - 1024.0;
            }
        }
        for (r, layer) in raw.rec_conv.iter_mut().enumerate() {
            for (i, v) in layer.iter_mut().enumerate() {
                *v = ((r * 37 + i * 3) & 0xffff) as u16;
            }
        }
        for a in 0..config::LAYERS / 4 {
            for h in 0..config::KV_HEADS {
                for pos in 0..len {
                    for d in 0..config::HEAD_DIM {
                        let idx = (h * len + pos) * config::HEAD_DIM + d;
                        raw.kv_k[a][idx] = ((a * 1000 + h * 100 + pos * 10 + d) & 0xffff) as u16;
                        raw.kv_v[a][idx] = ((0xf000 + a * 100 + h * 10 + pos + d) & 0xffff) as u16;
                    }
                }
            }
        }
        raw
    }

    /// Port-added: loading a raw state fills recurrence/conv bytes little-endian
    /// and KV rows head-major in the cache, preserving bytes outside the state's
    /// rows, and a slice copies back to a raw state of the slice length
    /// (`memory_adapter.zig:101`, `:127`).
    #[test]
    fn raw_cache_roundtrip_keeps_layer_and_head_layout() {
        let len = 5usize;
        let capacity = 8usize;
        let src = sample_raw(len);
        let mut cache = HostCache::new(capacity);
        cache.has_last = true;
        // stale bytes outside the stream's rows survive the load (paged-style arena)
        if let HostBlock::Attention { keys, .. } = &mut cache.blocks[3] {
            let stale = (capacity + 6) * config::HEAD_DIM + 17;
            keys[stale] = 0xbeef;
        }
        load_raw_into_cache(&mut cache, &src).unwrap();
        assert_eq!(cache.len, len);
        assert!(!cache.has_last);
        assert_eq!(cache.blocks.len(), config::LAYERS);

        let mut r_idx = 0usize;
        let mut a_idx = 0usize;
        for (layer, block) in cache.blocks.iter().enumerate() {
            match block {
                HostBlock::Delta { recurrence, conv } => {
                    assert!(config::linear(layer));
                    for (i, value) in src.rec_state[r_idx].iter().enumerate() {
                        assert_eq!(&recurrence[i * 4..i * 4 + 4], &value.to_le_bytes());
                    }
                    for (i, value) in src.rec_conv[r_idx].iter().enumerate() {
                        assert_eq!(&conv[i * 2..i * 2 + 2], &value.to_le_bytes());
                    }
                    r_idx += 1;
                }
                HostBlock::Attention { keys, values } => {
                    assert!(!config::linear(layer));
                    for h in 0..config::KV_HEADS {
                        let base = h * capacity * config::HEAD_DIM;
                        let src_base = h * len * config::HEAD_DIM;
                        for i in 0..len * config::HEAD_DIM {
                            assert_eq!(keys[base + i], src.kv_k[a_idx][src_base + i]);
                            assert_eq!(values[base + i], src.kv_v[a_idx][src_base + i]);
                        }
                        // rows past `len` stay untouched (the planted stale word in layer 3 included)
                        let stale = (capacity + 6) * config::HEAD_DIM + 17;
                        for i in len * config::HEAD_DIM..capacity * config::HEAD_DIM {
                            let expect = if layer == 3 && h == 1 && base + i == stale {
                                0xbeef
                            } else {
                                0
                            };
                            assert_eq!(keys[base + i], expect);
                            assert_eq!(values[base + i], 0);
                        }
                    }
                    if layer == 3 {
                        let stale = (capacity + 6) * config::HEAD_DIM + 17;
                        assert_eq!(keys[stale], 0xbeef);
                    }
                    a_idx += 1;
                }
            }
        }
        assert_eq!(r_idx, 18);
        assert_eq!(a_idx, 6);

        // copy rows 2..5 back out: linear state whole, attention rows shifted
        let start = 2usize;
        let count = 3usize;
        let mut dst = RawState::new(arch_spec(), count as u32);
        copy_cache_slice_to_raw(&cache, start, count, &mut dst).unwrap();
        assert_eq!(dst.len as usize, count);
        for r in 0..18 {
            assert_eq!(dst.rec_state[r], src.rec_state[r]);
            assert_eq!(dst.rec_conv[r], src.rec_conv[r]);
        }
        for a in 0..6 {
            for h in 0..config::KV_HEADS {
                for pos in 0..count {
                    for d in 0..config::HEAD_DIM {
                        let dst_idx = (h * count + pos) * config::HEAD_DIM + d;
                        let src_idx = (h * len + start + pos) * config::HEAD_DIM + d;
                        assert_eq!(dst.kv_k[a][dst_idx], src.kv_k[a][src_idx]);
                        assert_eq!(dst.kv_v[a][dst_idx], src.kv_v[a][src_idx]);
                    }
                }
            }
        }
    }

    /// Port-added: the explicit host refusals replace upstream's debug asserts
    /// (`memory_adapter.zig:103`, `:128`).
    #[test]
    fn layouts_and_bounds_are_refused() {
        // raw longer than capacity
        let mut cache = HostCache::new(2);
        let src = sample_raw(3);
        assert_eq!(
            load_raw_into_cache(&mut cache, &src),
            Err(Error::RawTooLong)
        );

        // raw of another length than its own declared geometry
        let mut wrong = RawState::new(arch_spec(), 4);
        wrong.len = 3;
        let mut cache = HostCache::new(8);
        assert_eq!(
            load_raw_into_cache(&mut cache, &wrong),
            Err(Error::LayoutMismatch)
        );

        // wrong cache block count/geometry
        let mut short = HostCache::new(8);
        short.blocks.pop();
        assert_eq!(
            load_raw_into_cache(&mut short, &sample_raw(2)),
            Err(Error::LayoutMismatch)
        );

        let mut cache = HostCache::new(8);
        let src = sample_raw(4);
        load_raw_into_cache(&mut cache, &src).unwrap();
        // slice past the committed length
        let mut dst = RawState::new(arch_spec(), 3);
        assert_eq!(
            copy_cache_slice_to_raw(&cache, 2, 3, &mut dst),
            Err(Error::LayoutMismatch)
        );
        // destination of another length
        let mut dst = RawState::new(arch_spec(), 2);
        assert_eq!(
            copy_cache_slice_to_raw(&cache, 0, 3, &mut dst),
            Err(Error::LayoutMismatch)
        );
        // overflowing start + len
        let mut dst = RawState::new(arch_spec(), 1);
        assert_eq!(
            copy_cache_slice_to_raw(&cache, usize::MAX, 2, &mut dst),
            Err(Error::LayoutMismatch)
        );
        assert_eq!(Error::RawTooLong.to_string(), "RawTooLong");
        assert_eq!(Error::LayoutMismatch.to_string(), "LayoutMismatch");
    }
}
