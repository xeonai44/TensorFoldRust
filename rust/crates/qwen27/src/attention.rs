//! M5 target attention owns scratch and cache movement; the model owns
//! projections, caches and admission.
//!
//! Port of `zig/src/families/qwen27/attention.zig` (400 lines) — the
//! scratch/Binding/Attention triple, the fingerprint checks, and the
//! preprocess/encode/keep walks. macOS-gated (the Metal host).

#![cfg(target_os = "macos")]

use sha2::{Digest, Sha256};
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

pub use crate::attention_plan::Plan;
use crate::attention_plan::{self as planning};
use crate::glue;

/// Why an attention step refused (upstream attention.zig's error set).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    TargetAttentionShape,
    AttentionLimits,
    AttentionCapacity,
    AttentionCacheStride,
    AttentionBuffer,
    AttentionAlias,
    AttentionNotUploaded,
    AttentionKeep,
    PromptRowsNotChain,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::TargetAttentionShape => "the attention's parameters are not the target's",
            Error::AttentionLimits => "the attention's limits are exceeded",
            Error::AttentionCapacity => "the cache's capacity is exceeded",
            Error::AttentionCacheStride => "the cache's stride is wrong",
            Error::AttentionBuffer => "an attention buffer's bounds are wrong",
            Error::AttentionAlias => "two attention buffers alias",
            Error::AttentionNotUploaded => "the attention's plan was not uploaded",
            Error::AttentionKeep => "the keep's rows are wrong",
            Error::PromptRowsNotChain => "the prompt rows are not a chain",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// A paged stream's table (u32 page ids, 256 rows a page) and the bytes
/// from one page to the next in the arena (upstream attention.zig:14 Pages).
#[derive(Clone)]
pub struct Pages {
    pub table: Ref,
    pub page_bytes: u64,
}

/// One stream's attention cache (upstream attention.zig:8  Cache).
#[derive(Clone)]
pub struct Cache {
    pub keys: Ref,
    pub values: Ref,
    pub capacity: u32,
    pub key_stride: u32,
    pub value_stride: u32,
    /// TF_QWEN27_METAL_KV_PAGES: keys and values are this layer's part of
    /// every page; rows found through the table.
    pub pages: Option<Pages>,
}

/// A borrowed buffer reference (upstream projection.zig's Ref).
#[derive(Clone)]
pub struct Ref {
    pub buffer: Buffer,
    pub offset: usize,
}

impl Ref {
    fn span_aligned(&self, bytes: usize, alignment: usize) -> Result<(), Error> {
        span_aligned(self, bytes, alignment)
    }
    fn span(&self, bytes: usize) -> Result<(), Error> {
        span(self, bytes)
    }
}

/// One buffer span in bounds (upstream attention_views.zig:7 span).
pub fn span(r: &Ref, bytes: usize) -> Result<(), Error> {
    span_aligned(r, bytes, 2)
}

/// One buffer span in bounds and aligned at `alignment` (upstream
/// attention_views.zig:10 spanAligned).
pub fn span_aligned(r: &Ref, bytes: usize, alignment: usize) -> Result<(), Error> {
    if r.offset > r.buffer.len()
        || bytes > r.buffer.len() - r.offset
        || r.offset % alignment != 0
    {
        return Err(Error::AttentionBuffer);
    }
    Ok(())
}

/// Two spans on the same buffer must not overlap (upstream
/// attention_views.zig:13 disjoint).
pub fn disjoint(a: &Ref, an: usize, b: &Ref, bn: usize) -> Result<(), Error> {
    if a.buffer.id() == b.buffer.id()
        && a.offset < b.offset + bn
        && b.offset < a.offset + an
    {
        return Err(Error::AttentionAlias);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct CachePtrs {
    keys: u64,
    values: u64,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct PackArgs {
    rows: u32,
    packed_rows: u32,
    heads: u32,
    kv_heads: u32,
    dim: u32,
    group: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct PromptArgs {
    start: i32,
    rows: i32,
    chunks: i32,
    rp: i32,
    key_stride: i32,
    value_stride: i32,
    scale2: f32,
}

/// The attention's limits (upstream attention.zig:11  Limits; the numeric
/// shape selects the validation geometry while shared_prefix selects the
/// allocation's execution mode).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub rows: u32,
    pub streams: u32,
    pub keys: u32,
    pub shared_prefix: bool,
    pub geometry: planning::Geometry,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            rows: 128,
            streams: 8,
            keys: 32768,
            shared_prefix: true,
            geometry: planning::Geometry::default(),
        }
    }
}

fn valid_limits(limits: &Limits) -> Result<(), Error> {
    limits
        .geometry
        .check()
        .map_err(|_| Error::TargetAttentionShape)?;
    if limits.rows == 0
        || limits.rows > 128
        || limits.streams == 0
        || limits.streams > 8
        || limits.keys == 0
        || limits.keys > i32::MAX as u32 / limits.geometry.dim
    {
        return Err(Error::AttentionLimits);
    }
    Ok(())
}

/// The immutable descriptors a layer owns until its command buffer is
/// terminal (upstream attention.zig:17  Binding).
pub struct Binding {
    buffers: [Buffer; 3],
    limits: Limits,
    uploaded: Option<[u8; 32]>,
    streams: u32,
    pointers: Vec<CachePtrs>,
    strides: Vec<[u32; 2]>,
    kept: Option<u32>,
}

impl Binding {
    pub fn init(device: &Device, limits: Limits) -> Result<Binding, Error> {
        valid_limits(&limits)?;
        let mut buffers: [Option<Buffer>; 3] = [None, None, None];
        for (bytes, slot) in [
            (104 * 4, 0),
            (8 * 16, 1),
            (limits.rows as usize * 16, 2),
        ] {
            buffers[slot] = Some(device.buffer_with_options(
                bytes,
                tensorfold_metal::MTLResourceOptions::StorageModeShared,
            ));
        }
        let buffers: [Buffer; 3] = buffers.map(|b| b.expect("three buffers"));
        Ok(Binding {
            buffers,
            limits,
            uploaded: None,
            streams: 0,
            pointers: Vec::new(),
            strides: Vec::new(),
            kept: None,
        })
    }

    pub fn get(&self, field: BindingField) -> Ref {
        Ref { buffer: self.buffers[field as usize].clone(), offset: 0 }
    }

    /// The plan's metadata and the caches' GPU pointers (upstream
    /// attention.zig:30  upload).
    pub fn upload(&mut self, plan: &Plan, caches: &[Cache]) -> Result<(), Error> {
        if plan.rows > self.limits.rows
            || plan.streams > self.limits.streams
            || caches.len() != plan.streams as usize
            || !plan.geometry.same_shape(self.limits.geometry)
        {
            return Err(Error::AttentionLimits);
        }
        let geometry = self.limits.geometry;
        let mut meta = plan.meta;
        let mut table = vec![CachePtrs { keys: 0, values: 0 }; 8];
        for (i, cache) in caches.iter().enumerate() {
            let at = 8 + i * 12;
            let start = meta[at + 4] as u32;
            let rows = meta[at + 2] as u32;
            if cache.capacity == 0
                || cache.capacity > i32::MAX as u32 / geometry.dim
                || start as u64 + rows as u64 > cache.capacity as u64
            {
                return Err(Error::AttentionCapacity);
            }
            let ks = if cache.key_stride == 0 {
                cache.capacity * geometry.dim
            } else {
                cache.key_stride
            };
            let vs = if cache.value_stride == 0 {
                cache.capacity * geometry.dim
            } else {
                cache.value_stride
            };
            if (ks as u64) < cache.capacity as u64 * geometry.dim as u64
                || (vs as u64) < cache.capacity as u64 * geometry.dim as u64
                || ks > i32::MAX as u32
                || vs > i32::MAX as u32
            {
                return Err(Error::AttentionCacheStride);
            }
            cache.keys.span_aligned(cache_bytes(cache, true, geometry), 16)?;
            cache.values.span_aligned(cache_bytes(cache, false, geometry), 16)?;
            disjoint(
                &cache.keys,
                cache_bytes(cache, true, geometry),
                &cache.values,
                cache_bytes(cache, false, geometry),
            )?;
            for prior in caches.iter().take(i) {
                for key in [true, false] {
                    for prior_key in [true, false] {
                        disjoint(
                            if key { &cache.keys } else { &cache.values },
                            cache_bytes(cache, key, geometry),
                            if prior_key { &prior.keys } else { &prior.values },
                            cache_bytes(prior, prior_key, geometry),
                        )?;
                    }
                }
            }
            table[i] = CachePtrs {
                keys: cache.keys.buffer.inner.gpu_address() + cache.keys.offset as u64,
                values: cache.values.buffer.inner.gpu_address()
                    + cache.values.offset as u64,
            };
            meta[at + 7] = ks as i32;
            meta[at + 8] = vs as i32;
        }
        {
            let mut caches_buf = self.buffers[BindingField::Caches as usize].clone();
            let bytes: Vec<u8> = table
                .iter()
                .flat_map(|p| {
                    [p.keys.to_le_bytes(), p.values.to_le_bytes()].concat()
                })
                .collect();
            caches_buf.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        {
            let mut meta_buf = self.buffers[BindingField::Meta as usize].clone();
            let bytes: Vec<u8> = meta.iter().flat_map(|w| w.to_le_bytes()).collect();
            meta_buf.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        self.uploaded = Some(fingerprint(plan));
        self.streams = plan.streams;
        self.pointers = table;
        self.strides = (0..caches.len())
            .map(|i| [meta[8 + i * 12 + 7] as u32, meta[8 + i * 12 + 8] as u32])
            .collect();
        self.kept = None;
        Ok(())
    }

    pub fn check(&self, plan: &Plan, caches: &[Cache]) -> Result<(), Error> {
        let uploaded = self.uploaded.as_ref().ok_or(Error::AttentionNotUploaded)?;
        if *uploaded != fingerprint(plan) {
            return Err(Error::AttentionNotUploaded);
        }
        self.check_caches(caches, plan.geometry)?;
        for (i, cache) in caches.iter().enumerate() {
            let at = 8 + i * 12;
            if plan.meta[at + 4] as u64 + plan.meta[at + 2] as u64 > cache.capacity as u64 {
                return Err(Error::AttentionCapacity);
            }
        }
        Ok(())
    }

    fn check_caches(
        &self,
        caches: &[Cache],
        geometry: planning::Geometry,
    ) -> Result<(), Error> {
        let Some(_) = self.uploaded else {
            return Err(Error::AttentionNotUploaded);
        };
        if caches.len() != self.streams as usize {
            return Err(Error::AttentionNotUploaded);
        }
        for (i, cache) in caches.iter().enumerate() {
            if cache.capacity == 0
                || cache.capacity > i32::MAX as u32 / geometry.dim
                || cache.keys.buffer.inner.gpu_address() + cache.keys.offset as u64
                    != self.pointers[i].keys
                || cache.values.buffer.inner.gpu_address() + cache.values.offset as u64
                    != self.pointers[i].values
            {
                return Err(Error::AttentionNotUploaded);
            }
            let ks = if cache.key_stride == 0 {
                cache.capacity * geometry.dim
            } else {
                cache.key_stride
            };
            let vs = if cache.value_stride == 0 {
                cache.capacity * geometry.dim
            } else {
                cache.value_stride
            };
            if ks != self.strides[i][0] || vs != self.strides[i][1] {
                return Err(Error::AttentionNotUploaded);
            }
        }
        Ok(())
    }

    /// A device-side keep's admission (upstream attention.zig:105
    /// admitDeviceKeep).
    pub fn admit_device_keep(
        &mut self,
        plan: &Plan,
        caches: &[Cache],
        dispatch_rows: u32,
    ) -> Result<(), Error> {
        self.check(plan, caches)?;
        if dispatch_rows == 0 || dispatch_rows > plan.rows || dispatch_rows > self.limits.rows {
            return Err(Error::AttentionKeep);
        }
        self.kept = Some(dispatch_rows);
        Ok(())
    }

    /// The keep map's upload (upstream attention.zig:112  uploadKeep).
    pub fn upload_keep(
        &mut self,
        plan: &Plan,
        caches: &[Cache],
        paths: &[&[u32]],
    ) -> Result<u32, Error> {
        self.check(plan, caches)?;
        let rows = plan.keep_rows(paths).map_err(|_| Error::AttentionKeep)?;
        if rows.len() > self.limits.rows as usize {
            return Err(Error::AttentionKeep);
        }
        {
            let mut keep_buf = self.buffers[BindingField::KeepMap as usize].clone();
            let bytes: Vec<u8> = rows
                .iter()
                .flat_map(|r| {
                    [r.stream.to_le_bytes(), r.source.to_le_bytes(), r.destination.to_le_bytes(), r.row.to_le_bytes()].concat()
                })
                .collect();
            keep_buf.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        self.kept = Some(rows.len() as u32);
        Ok(self.kept.unwrap())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum BindingField {
    Meta = 0,
    Caches = 1,
    KeepMap = 2,
}

/// The arithmetic workspace (upstream attention.zig:119  Scratch).
pub struct Scratch {
    buffers: Vec<Buffer>,
    limits: Limits,
    pub tiles: u32,
    pub chunks: u32,
    pub tail_chunks: u32,
    uploaded: Option<[u8; 32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
#[allow(dead_code)] // the fields the tranches' launches read in order
pub enum Field {
    TileStream = 0,
    QRows = 1,
    Nodes = 2,
    Paths = 3,
    Positions = 4,
    Qa = 5,
    Qb = 6,
    Poa = 7,
    Pma = 8,
    Pla = 9,
    Pob = 10,
    Pmb = 11,
    Plb = 12,
    KeepK = 13,
    KeepV = 14,
}

impl Scratch {
    pub fn init(device: &Device, limits: Limits) -> Result<Scratch, Error> {
        valid_limits(&limits)?;
        let tiles = (limits.rows as usize * 6).div_ceil(16) + limits.streams as usize;
        let chunks = limits.keys as usize / 512 + usize::from(limits.keys as usize % 512 != 0);
        let rp = tiles * 16;
        let a: usize = if limits.shared_prefix { 4 * chunks * rp } else { 0 };
        let tail_chunks = if limits.shared_prefix { 2 } else { chunks };
        let b: usize = 4 * tail_chunks * limits.rows as usize * 16;
        let sizes: [usize; 15] = [
            tiles * 4,
            rp * 4,
            limits.rows as usize * 2 * 4,
            limits.rows as usize * 128 * 4,
            limits.rows as usize * 4,
            4 * rp * 256 * 2,
            4 * limits.rows as usize * 16 * 256 * 2,
            a * 256 * 4,
            a * 4,
            a * 4,
            b * 256 * 4,
            b * 4,
            b * 4,
            limits.rows as usize * 4 * 256 * 2,
            limits.rows as usize * 4 * 256 * 2,
        ];
        let mut buffers = Vec::with_capacity(sizes.len());
        for allocation_bytes in sizes {
            buffers.push(device.buffer_with_options(
                allocation_bytes.max(16),
                tensorfold_metal::MTLResourceOptions::StorageModeShared,
            ));
        }
        Ok(Scratch {
            buffers,
            limits,
            tiles: tiles as u32,
            chunks: chunks as u32,
            tail_chunks: tail_chunks as u32,
            uploaded: None,
        })
    }

    pub fn get(&self, field: Field) -> Ref {
        Ref { buffer: self.buffers[field as usize].clone(), offset: 0 }
    }

    pub fn bytes(&self) -> usize {
        self.buffers.iter().map(|b| b.len()).sum()
    }

    /// The plan's host arrays into the scratch (upstream attention.zig:145
    /// upload).
    pub fn upload(&mut self, plan: &Plan) -> Result<(), Error> {
        if plan.rows > self.limits.rows
            || plan.streams > self.limits.streams
            || plan.tiles > self.tiles
            || plan.prefix_chunks > self.chunks
            || plan.tail_chunks > self.tail_chunks
            || plan.geometry.shared_prefix != self.limits.shared_prefix
        {
            return Err(Error::AttentionLimits);
        }
        for (field, values) in [
            (Field::TileStream, &plan.tile_stream),
            (Field::QRows, &plan.q_rows),
            (Field::Nodes, &plan.nodes),
            (Field::Paths, &plan.paths),
            (Field::Positions, &plan.positions),
        ] {
            let mut buf = self.buffers[field as usize].clone();
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            buf.bytes_mut()[..bytes.len()].copy_from_slice(&bytes);
        }
        self.uploaded = Some(fingerprint(plan));
        Ok(())
    }

    pub fn check(&self, plan: &Plan) -> Result<(), Error> {
        let uploaded = self.uploaded.as_ref().ok_or(Error::AttentionNotUploaded)?;
        if *uploaded != fingerprint(plan) {
            return Err(Error::AttentionNotUploaded);
        }
        Ok(())
    }
}

/// The plan's descriptor identity (upstream attention_views.zig:17
/// fingerprint). The canonical 27B keeps its original hash; any other
/// numeric shape hashes its four shape words first, and paired plans hash
/// their mates while unpaired plans keep their hash.
pub fn fingerprint(plan: &Plan) -> [u8; 32] {
    let mut hash = Sha256::new();
    if !plan.geometry.same_shape(planning::Geometry::default()) {
        for w in [
            plan.geometry.heads,
            plan.geometry.kv_heads,
            plan.geometry.dim,
            plan.geometry.rotary,
        ] {
            hash.update(w.to_ne_bytes());
        }
    }
    for w in plan.meta {
        hash.update(w.to_le_bytes());
    }
    for values in [&plan.tile_stream, &plan.q_rows, &plan.nodes, &plan.paths, &plan.positions] {
        for v in values {
            hash.update(v.to_le_bytes());
        }
    }
    if plan.pairs > 0 {
        for v in &plan.mates {
            hash.update(v.to_le_bytes());
        }
    }
    hash.finalize().into()
}

/// The cache's byte span for its geometry (upstream attention_views.zig:31
/// cacheBytes).
pub fn cache_bytes(cache: &Cache, key: bool, geometry: planning::Geometry) -> usize {
    cache_bytes_shape(
        cache.capacity,
        cache.key_stride,
        cache.value_stride,
        key,
        geometry,
    )
}

fn cache_bytes_shape(
    capacity: u32,
    key_stride: u32,
    value_stride: u32,
    key: bool,
    geometry: planning::Geometry,
) -> usize {
    let requested = if key { key_stride } else { value_stride };
    let stride: usize = if requested == 0 {
        capacity as usize * geometry.dim as usize
    } else {
        requested as usize
    };
    ((geometry.kv_heads as usize - 1) * stride
        + capacity as usize * geometry.dim as usize)
        * 2
}

/// An operand outside `cache`'s rows; a paged cache's arena holds only
/// pages, so an operand in it at all is an alias (upstream
/// attention_views.zig:37 apart).
pub fn apart(
    cache: &Cache,
    geometry: planning::Geometry,
    operand: &Ref,
    bytes: usize,
) -> Result<(), Error> {
    if cache.pages.is_some() {
        if operand.buffer.id() == cache.keys.buffer.id()
            || operand.buffer.id() == cache.values.buffer.id()
        {
            return Err(Error::AttentionAlias);
        }
        return Ok(());
    }
    disjoint(&cache.keys, cache_bytes(cache, true, geometry), operand, bytes)?;
    disjoint(&cache.values, cache_bytes(cache, false, geometry), operand, bytes)
}

/// The token pitch of the keys (upstream attention_views.zig:46 keyStride).
pub fn key_stride(p: &Preprocess<'_>) -> u32 {
    if p.key_row_stride == 0 {
        2 * p.geometry.kv_heads * p.geometry.dim
    } else {
        p.key_row_stride
    }
}

/// The key span a preprocess reads (upstream attention_views.zig:49
/// keyBytes).
pub fn key_bytes(p: &Preprocess<'_>) -> usize {
    let width = p.geometry.kv_heads as usize * p.geometry.dim as usize;
    if p.key_row_stride == 0 {
        p.rows as usize * width * 4
    } else {
        ((p.rows as usize - 1) * p.key_row_stride as usize + width) * 2
    }
}

/// The preprocess's refs (upstream attention.zig:169  Preprocess). `mixed`
/// carries the projection stage's interleaved K/V rows; `key`/`value` are
/// the legacy contiguous pair when present. `shift`/`rope` (yarn) ride the
/// unported fused prepare path and are left at their plain defaults here.
pub struct Preprocess<'a> {
    pub qg: &'a Ref,
    pub mixed: &'a Ref,
    pub q_gain: &'a Ref,
    pub k_gain: &'a Ref,
    pub norm_q: &'a Ref,
    pub norm_k: &'a Ref,
    pub query: &'a Ref,
    pub rotated_key: &'a Ref,
    pub positions: &'a Ref,
    pub rows: u32,
    pub eps: f32,
    pub theta: f64,
    pub h_end: u32,
    pub w_end: u32,
    pub plane: u32,
    pub geometry: planning::Geometry,
    pub key_row_stride: u32,
    pub key: Option<&'a Ref>,
    pub value: Option<&'a Ref>,
}

impl<'a> Preprocess<'a> {
    /// The plain-shape preprocess record (every extension at its upstream
    /// default): 27B geometry, no M-RoPE offsets, no legacy key/value pair.
    #[allow(clippy::too_many_arguments)]
    pub fn plain(
        qg: &'a Ref,
        mixed: &'a Ref,
        q_gain: &'a Ref,
        k_gain: &'a Ref,
        norm_q: &'a Ref,
        norm_k: &'a Ref,
        query: &'a Ref,
        rotated_key: &'a Ref,
        positions: &'a Ref,
        rows: u32,
        eps: f32,
        theta: f64,
    ) -> Preprocess<'a> {
        Preprocess {
            qg,
            mixed,
            q_gain,
            k_gain,
            norm_q,
            norm_k,
            query,
            rotated_key,
            positions,
            rows,
            eps,
            theta,
            h_end: 0,
            w_end: 0,
            plane: 0,
            geometry: planning::Geometry::default(),
            key_row_stride: 0,
            key: None,
            value: None,
        }
    }
}

/// Norm/RoPE views, validated before any direct cache or packed-query write
/// (upstream attention_prepare_views.zig:11 check).
pub fn check(p: &Preprocess<'_>) -> Result<(), Error> {
    p.geometry
        .check()
        .map_err(|_| Error::TargetAttentionShape)?;
    let g = p.geometry;
    let q_bytes = p.rows as usize * g.heads as usize * g.dim as usize * 2;
    let kv_bytes = p.rows as usize * g.kv_heads as usize * g.dim as usize * 2;
    let gain_bytes = g.dim as usize * 2;
    if p.rows == 0
        || p.rows as usize > crate::gpu_frame::MAX_ROWS
        || !p.eps.is_finite()
        || p.eps <= 0.0
        || !p.theta.is_finite()
        || p.theta <= 0.0
    {
        return Err(Error::TargetAttentionShape);
    }
    if p.key.is_some() != p.value.is_some()
        || (p.key.is_some() && p.key_row_stride != 0)
    {
        return Err(Error::TargetAttentionShape);
    }
    let kv_width = g.kv_heads * g.dim;
    if key_stride(p) < kv_width
        || (p.rows as u64 - 1) * key_stride(p) as u64 + kv_width as u64
            > u32::MAX as u64
    {
        return Err(Error::TargetAttentionShape);
    }
    let key = p.key.unwrap_or(p.mixed);
    let key_bytes = if p.key.is_some() { kv_bytes } else { key_bytes(p) };
    span(p.qg, 2 * q_bytes)?;
    span(key, key_bytes)?;
    span(p.q_gain, gain_bytes)?;
    span(p.k_gain, gain_bytes)?;
    span(p.norm_q, q_bytes)?;
    span(p.norm_k, kv_bytes)?;
    span(p.query, q_bytes)?;
    span(p.rotated_key, kv_bytes)?;
    if (p.h_end > 0 || p.w_end > 0) && p.plane < p.rows {
        return Err(Error::TargetAttentionShape);
    }
    let plane_rows: usize = if p.h_end > 0 || p.w_end > 0 {
        2 * p.plane as usize + p.rows as usize
    } else {
        p.rows as usize
    };
    span_aligned(p.positions, plane_rows * 4, 4)?;
    let outputs = [
        (p.norm_q, q_bytes),
        (p.norm_k, kv_bytes),
        (p.query, q_bytes),
        (p.rotated_key, kv_bytes),
    ];
    let inputs = [
        (p.qg, 2 * q_bytes),
        (key, key_bytes),
        (p.q_gain, gain_bytes),
        (p.k_gain, gain_bytes),
        (p.positions, plane_rows * 4),
    ];
    for (i, (dst, dst_bytes)) in outputs.iter().enumerate() {
        for (src, src_bytes) in &inputs {
            disjoint(dst, *dst_bytes, src, *src_bytes)?;
        }
        for (prior, prior_bytes) in &outputs[..i] {
            disjoint(dst, *dst_bytes, prior, *prior_bytes)?;
        }
    }
    Ok(())
}

/// The direct dispatch writes caches and QA, so these inputs and
/// descriptors must not alias either destination (upstream
/// attention_prepare_views.zig:41 checkCache).
#[allow(clippy::too_many_arguments)]
pub fn check_cache(
    p: &Preprocess<'_>,
    scratch: &Scratch,
    binding: &Binding,
    plan: &Plan,
    caches: &[Cache],
    out: &Ref,
) -> Result<(), Error> {
    check(p)?;
    if p.key.is_some()
        || p.value.is_some()
        || p.rows != plan.rows
        || !p.geometry.same_shape(plan.geometry)
        || p.key_row_stride != 0
    {
        return Err(Error::TargetAttentionShape);
    }
    let g = p.geometry;
    let qb = p.rows as usize * g.heads as usize * g.dim as usize * 2;
    let kb = p.rows as usize * g.kv_heads as usize * g.dim as usize * 2;
    let planes: usize = if p.h_end > 0 || p.w_end > 0 {
        2 * p.plane as usize + p.rows as usize
    } else {
        p.rows as usize
    };
    let operands = [
        (p.qg, 2 * qb),
        (p.mixed, key_bytes(p)),
        (p.q_gain, g.dim as usize * 2),
        (p.k_gain, g.dim as usize * 2),
        (p.positions, planes * 4),
        (p.norm_q, qb),
        (p.norm_k, kb),
        (p.query, qb),
        (p.rotated_key, kb),
    ];
    let qa = scratch.get(Field::Qa);
    let qab = plan.tiles as usize * 16 * g.kv_heads as usize * g.dim as usize * 2;
    span_aligned(&qa, qab, 16)?;
    for (r, bytes) in &operands {
        disjoint(&qa, qab, r, *bytes)?;
        for cache in caches {
            apart(cache, g, r, *bytes)?;
        }
    }
    for field in [Field::Nodes, Field::QRows, Field::TileStream, Field::Paths] {
        let r = scratch.get(field);
        for (dst, dst_bytes) in &operands[5..] {
            disjoint(&r, r.buffer.len(), dst, *dst_bytes)?;
        }
    }
    for b in &binding.buffers {
        let r = Ref {
            buffer: b.clone(),
            offset: 0,
        };
        for (dst, dst_bytes) in &operands[5..] {
            disjoint(&r, b.len(), dst, *dst_bytes)?;
        }
    }
    disjoint(&qa, qab, out, qb)?;
    disjoint(p.mixed, key_bytes(p), out, qb)?;
    for cache in caches {
        for b in &scratch.buffers {
            apart(
                cache,
                g,
                &Ref {
                    buffer: b.clone(),
                    offset: 0,
                },
                b.len(),
            )?;
        }
        for b in &binding.buffers {
            apart(
                cache,
                g,
                &Ref {
                    buffer: b.clone(),
                    offset: 0,
                },
                b.len(),
            )?;
        }
    }
    Ok(())
}

/// The attention kernels (upstream attention.zig:184  Attention).
pub struct Attention {
    prefix: [Pipeline; 16],
    io: [Pipeline; 10],
    /// the prompt-row kernels: built on chips with tensor units only
    prompt: Option<[Pipeline; 2]>,
}

impl Attention {
    pub fn init(device: &Device, library: &tensorfold_metal::Library, prompt: bool) -> Result<Attention, Error> {
        let mut prefix: Vec<Pipeline> = Vec::with_capacity(16);
        for i in 1..17 {
            let pipe = library
                .pipeline(device, &format!("q27_attn_prefix_{i}"), false)
                .map_err(|_| Error::TargetAttentionShape)?;
            prefix.push(pipe);
        }
        const IO_NAMES: [&str; 10] = [
            "q27_attn_pack_a",
            "q27_attn_pack_b",
            "q27_attn_append",
            "q27_attn_tail",
            "q27_attn_merge",
            "q27_attn_gather",
            "q27_attn_scatter",
            "q27_head_norm",
            "q27_rope",
            "q27_gate",
        ];
        let mut io: Vec<Pipeline> = Vec::with_capacity(10);
        for name in IO_NAMES {
            let pipe = library.pipeline(device, name, false).map_err(|_| Error::TargetAttentionShape)?;
            io.push(pipe);
        }
        let prompt_pipes = if prompt {
            let chunks = library
                .pipeline(device, "q27_attn_prompt_8", false)
                .map_err(|_| Error::TargetAttentionShape)?;
            let merge = library
                .pipeline(device, "q27_attn_prompt_merge", false)
                .map_err(|_| Error::TargetAttentionShape)?;
            Some([chunks, merge])
        } else {
            None
        };
        let _ = &prompt_pipes;
        let prefix: [Pipeline; 16] = match prefix.try_into() {
            Ok(p) => p,
            Err(_) => return Err(Error::TargetAttentionShape),
        };
        let io: [Pipeline; 10] = match io.try_into() {
            Ok(p) => p,
            Err(_) => return Err(Error::TargetAttentionShape),
        };
        Ok(Attention { prefix, io, prompt: prompt_pipes })
    }

    /// The pre-attention's norms and ropes (upstream attention.zig:218
    /// preprocess). The legacy contiguous kernel path is the one wired by
    /// `decode_round`; the fused mixed path (`attention_prepare::encode`
    /// over the M5 pipeline) stays a gap. Validation is the geometry-general
    /// upstream `check`.
    pub fn preprocess(&self, e: &Encoder<'_>, p: &Preprocess<'_>) -> Result<(), Error> {
        check(p)?;
        let g = p.geometry;
        let key = p.key.unwrap_or(p.mixed);
        e.set_pipeline(&self.io[7]);
        e.set_buffer(&p.qg.buffer, p.qg.offset, 0);
        e.set_buffer(&p.q_gain.buffer, p.q_gain.offset, 1);
        let head = glue::Head {
            width: g.dim,
            rows: p.rows * g.heads,
            stride: 2 * g.dim,
            activation: glue::Float::Bf16,
            gain: glue::Float::Bf16,
            eps: p.eps,
        };
        e.set_value(&head, 2);
        e.set_buffer(&p.norm_q.buffer, p.norm_q.offset, 3);
        e.dispatch_groups(((p.rows * g.heads) as u64, 1, 1), (64, 1, 1));
        e.set_pipeline(&self.io[7]);
        e.set_buffer(&key.buffer, key.offset, 0);
        e.set_buffer(&p.k_gain.buffer, p.k_gain.offset, 1);
        let head = glue::Head {
            width: g.dim,
            rows: p.rows * g.kv_heads,
            stride: g.dim,
            activation: glue::Float::Bf16,
            gain: glue::Float::Bf16,
            eps: p.eps,
        };
        e.set_value(&head, 2);
        e.set_buffer(&p.norm_k.buffer, p.norm_k.offset, 3);
        e.dispatch_groups(((p.rows * g.kv_heads) as u64, 1, 1), (64, 1, 1));
        e.barrier();
        for (x, y, heads) in [
            (&p.norm_q, &p.query, g.heads),
            (&p.norm_k, &p.rotated_key, g.kv_heads),
        ] {
            e.set_pipeline(&self.io[8]);
            e.set_buffer(&x.buffer, x.offset, 0);
            e.set_buffer(&p.positions.buffer, p.positions.offset, 1);
            let rope = glue::Rope {
                width: g.dim,
                heads,
                rows: p.rows,
                rotary: g.rotary,
                activation: glue::Float::Bf16,
                theta: p.theta as f32,
            };
            e.set_value(&rope, 2);
            e.set_buffer(&y.buffer, y.offset, 3);
            e.dispatch((g.dim as u64, heads as u64, p.rows as u64), (32, 1, 1));
        }
        e.barrier();
        Ok(())
    }

    /// The attention encode (upstream attention.zig:263  encode; the
    /// prompt/tail walks land with the decode_round tranche's callers).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        e: &Encoder<'_>,
        scratch: &Scratch,
        binding: &Binding,
        plan: &Plan,
        q: &Ref,
        k: &Ref,
        v: &Ref,
        out: &Ref,
        caches: &[Cache],
        raw_gate: Option<&Ref>,
        prompt: bool,
    ) -> Result<(), Error> {
        plan.geometry
            .check()
            .map_err(|_| Error::TargetAttentionShape)?;
        if plan.rows == 0 {
            return Err(Error::TargetAttentionShape);
        }
        let g = plan.geometry;
        let q_bytes = plan.rows as usize * g.heads as usize * g.dim as usize * 2;
        let kv_bytes = plan.rows as usize * g.kv_heads as usize * g.dim as usize * 2;
        scratch.check(plan)?;
        binding.check(plan, caches)?;
        q.span_aligned(q_bytes, 16)?;
        k.span(kv_bytes)?;
        v.span(kv_bytes)?;
        out.span(q_bytes)?;
        if let Some(gate) = raw_gate {
            gate.span(2 * q_bytes)?;
            disjoint(out, q_bytes, gate, 2 * q_bytes)?;
        }
        let operands = [
            (q, q_bytes),
            (k, kv_bytes),
            (v, kv_bytes),
            (out, q_bytes),
        ];
        for cache in caches {
            for (ref_, bytes) in &operands {
                apart(cache, g, ref_, *bytes)?;
            }
        }
        for buffer in &scratch.buffers {
            e.use_resource(buffer, 3);
        }
        for buffer in &binding.buffers {
            e.use_resource(buffer, 3);
        }
        for cache in caches {
            e.use_resource(&cache.keys.buffer, 3);
            e.use_resource(&cache.values.buffer, 3);
        }
        let args = PackArgs {
            rows: plan.rows,
            packed_rows: plan.tiles * 16,
            heads: g.heads,
            kv_heads: g.kv_heads,
            dim: g.dim,
            group: g.group(),
        };
        e.set_pipeline(&self.io[2]);
        for (j, r) in [
            k,
            v,
            &binding.get(BindingField::Caches),
            &binding.get(BindingField::Meta),
            &scratch.get(Field::Nodes),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(&r.buffer, r.offset, j);
        }
        e.set_value(&args, 5);
        e.dispatch(
            (g.dim as u64, g.kv_heads as u64, plan.rows as u64),
            (32, 4, 1),
        );
        e.set_pipeline(&self.io[0]);
        for (j, r) in [q, &scratch.get(Field::QRows), &scratch.get(Field::Qa)]
            .iter()
            .enumerate()
        {
            e.set_buffer(&r.buffer, r.offset, j);
        }
        e.set_value(&args, 3);
        e.dispatch(
            (g.dim as u64, args.packed_rows as u64, g.kv_heads as u64),
            (32, 4, 1),
        );
        if prompt && self.prompt.is_some() && plan.geometry.shared_prefix && plan.streams == 1 {
            e.barrier();
            self.prompt_rows(e, scratch, binding, plan, out)?;
        } else {
            self.tree_rows(e, scratch, binding, plan, q, out, &args)?;
        }
        if let Some(gate) = raw_gate {
            e.set_pipeline(&self.io[9]);
            e.set_buffer(&out.buffer, out.offset, 0);
            e.set_buffer(&gate.buffer, gate.offset, 1);
            let element = glue::Element {
                width: g.dim,
                heads: g.heads,
                rows: plan.rows,
                activation: glue::Float::Bf16,
            };
            e.set_value(&element, 2);
            e.set_buffer(&out.buffer, out.offset, 3);
            e.dispatch(
                (g.dim as u64, g.heads as u64, plan.rows as u64),
                (32, 1, 1),
            );
            e.barrier();
        }
        Ok(())
    }

    /// A prompt chunk's rows over absolute 512-key chunks, merged in key
    /// order (upstream attention.zig:319  promptRows).
    fn prompt_rows(
        &self,
        e: &Encoder<'_>,
        scratch: &Scratch,
        binding: &Binding,
        plan: &Plan,
        out: &Ref,
    ) -> Result<(), Error> {
        let start = plan.meta[planning::GLOBAL_WORDS + 4];
        for (i, position) in plan.positions.iter().enumerate() {
            if *position != start + i as i32 {
                return Err(Error::PromptRowsNotChain); // the kernel places row i at start + i
            }
        }
        let chunks =
            ((start + plan.rows as i32 + planning::CHUNK as i32 - 1) / planning::CHUNK as i32) as u32;
        if chunks > scratch.chunks || plan.tiles > scratch.tiles {
            return Err(Error::AttentionLimits);
        }
        let args = PromptArgs {
            start,
            rows: plan.rows as i32,
            chunks: chunks as i32,
            rp: (plan.tiles * 16) as i32,
            key_stride: binding.strides[0][0] as i32,
            value_stride: binding.strides[0][1] as i32,
            scale2: 0.0625 * std::f64::consts::LOG2_E as f32,
        };
        let pairs = 4; // 8 simdgroups: four pairs, each halving the head dim of one 16-row tile
        let prompt = self.prompt.as_ref().unwrap();
        e.set_pipeline(&prompt[0]);
        e.set_buffer(&scratch.get(Field::Qa).buffer, 0, 0);
        e.set_buffer(&binding.get(BindingField::Caches).buffer, 0, 1);
        e.set_value(&args, 2);
        e.set_buffer(&scratch.get(Field::Poa).buffer, 0, 3);
        e.set_buffer(&scratch.get(Field::Pma).buffer, 0, 4);
        e.set_buffer(&scratch.get(Field::Pla).buffer, 0, 5);
        e.dispatch_groups(
            (
                4,
                chunks as u64,
                (plan.tiles as usize + pairs - 1).div_ceil(pairs) as u64,
            ),
            ((32 * 2 * pairs) as u64, 1, 1),
        );
        e.barrier();
        e.set_pipeline(&prompt[1]);
        e.set_buffer(&scratch.get(Field::Poa).buffer, 0, 0);
        e.set_buffer(&scratch.get(Field::Pma).buffer, 0, 1);
        e.set_buffer(&scratch.get(Field::Pla).buffer, 0, 2);
        e.set_value(&args, 3);
        e.set_buffer(&out.buffer, out.offset, 4);
        e.dispatch_groups((4, (plan.rows * 6) as u64, 1), (32, 1, 1));
        e.barrier();
        Ok(())
    }

    /// Trees and decoded rows: cached keys by chunk (prefix), the round's
    /// own by ancestor path (tail), merged (upstream attention.zig:350
    /// treeRows).
    #[allow(clippy::too_many_arguments)] // upstream treeRows's own shape
    fn tree_rows(
        &self,
        e: &Encoder<'_>,
        scratch: &Scratch,
        binding: &Binding,
        plan: &Plan,
        q: &Ref,
        out: &Ref,
        args: &PackArgs,
    ) -> Result<(), Error> {
        e.set_pipeline(&self.io[1]);
        e.set_buffer(&q.buffer, q.offset, 0);
        e.set_buffer(&scratch.get(Field::Qb).buffer, 0, 1);
        e.set_value(args, 2);
        e.dispatch(
            (256, 16, (4 * plan.rows) as u64),
            (32, 4, 1),
        );
        e.barrier();
        let scale: f32 = 0.0625;
        if plan.prefix_chunks > 0 {
            let sg = plan.tiles.min(8); // 8 simdgroups a threadgroup
            e.set_pipeline(&self.prefix[sg as usize - 1]);
            e.set_buffer(&scratch.get(Field::Qa).buffer, 0, 0);
            e.set_buffer(&binding.get(BindingField::Caches).buffer, 0, 1);
            e.set_value(&scale, 2);
            e.set_buffer(&binding.get(BindingField::Meta).buffer, 0, 3);
            e.set_buffer(&scratch.get(Field::TileStream).buffer, 0, 4);
            e.set_buffer(&scratch.get(Field::Poa).buffer, 0, 5);
            e.set_buffer(&scratch.get(Field::Pma).buffer, 0, 6);
            e.set_buffer(&scratch.get(Field::Pla).buffer, 0, 7);
            e.dispatch_groups(
                (
                    4,
                    plan.prefix_chunks as u64,
                    (plan.tiles as usize + sg as usize - 1).div_ceil(sg as usize) as u64,
                ),
                (32 * sg as u64, 1, 1),
            );
            e.barrier();
        }
        e.set_pipeline(&self.io[3]);
        e.set_buffer(&scratch.get(Field::Qb).buffer, 0, 0);
        e.set_buffer(&binding.get(BindingField::Caches).buffer, 0, 1);
        e.set_value(&scale, 2);
        e.set_buffer(&binding.get(BindingField::Meta).buffer, 0, 3);
        for (i, field) in [
            Field::Paths,
            Field::Nodes,
            Field::Poa,
            Field::Pma,
            Field::Pla,
            Field::Pob,
            Field::Pmb,
            Field::Plb,
        ]
        .iter()
        .enumerate()
        {
            let r = scratch.get(*field);
            e.set_buffer(&r.buffer, 0, 4 + i);
        }
        e.dispatch_groups(
            (4, plan.tail_chunks as u64, plan.rows as u64),
            (128, 1, 1),
        );
        e.barrier();
        e.set_pipeline(&self.io[4]);
        for (j, r) in [
            &scratch.get(Field::Poa),
            &scratch.get(Field::Pma),
            &scratch.get(Field::Pla),
            &scratch.get(Field::Pob),
            &scratch.get(Field::Pmb),
            &scratch.get(Field::Plb),
            &binding.get(BindingField::Meta),
            &scratch.get(Field::Nodes),
            out,
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(&r.buffer, r.offset, j);
        }
        e.dispatch_groups((4, (plan.rows * 6) as u64, 1), (32, 1, 1));
        e.barrier();
        Ok(())
    }

    /// The keep's gather and scatter (upstream attention.zig:386  keep).
    pub fn keep(
        &self,
        e: &Encoder<'_>,
        scratch: &Scratch,
        binding: &Binding,
        kept: u32,
        caches: &[Cache],
    ) -> Result<(), Error> {
        if kept > scratch.limits.rows
            || binding.kept.is_none()
            || binding.kept.unwrap() != kept
        {
            return Err(Error::AttentionKeep);
        }
        binding.check_caches(caches, scratch.limits.geometry)?;
        for buffer in &scratch.buffers {
            e.use_resource(buffer, 3);
        }
        for buffer in &binding.buffers {
            e.use_resource(buffer, 3);
        }
        if kept == 0 {
            return Ok(());
        }
        for cache in caches {
            e.use_resource(&cache.keys.buffer, 3);
            e.use_resource(&cache.values.buffer, 3);
        }
        e.set_pipeline(&self.io[5]);
        for (j, r) in [
            &binding.get(BindingField::Caches),
            &binding.get(BindingField::Meta),
            &binding.get(BindingField::KeepMap),
            &scratch.get(Field::KeepK),
            &scratch.get(Field::KeepV),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(&r.buffer, r.offset, j);
        }
        e.set_value(&kept, 5);
        e.dispatch((256, 4, kept as u64), (32, 4, 1));
        e.barrier();
        e.set_pipeline(&self.io[6]);
        for (j, r) in [
            &scratch.get(Field::KeepK),
            &scratch.get(Field::KeepV),
            &binding.get(BindingField::Caches),
            &binding.get(BindingField::Meta),
            &binding.get(BindingField::KeepMap),
        ]
        .iter()
        .enumerate()
        {
            e.set_buffer(&r.buffer, r.offset, j);
        }
        e.set_value(&kept, 5);
        e.dispatch((256, 4, kept as u64), (32, 4, 1));
        e.barrier();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cache and pack descriptors match native pointer and six-word ABI
    /// (upstream's first test).
    #[test]
    fn the_descriptor_sizes_pin() {
        assert_eq!(16, std::mem::size_of::<CachePtrs>());
        assert_eq!(24, std::mem::size_of::<PackArgs>());
        assert_eq!(16, std::mem::size_of::<planning::KeepRow>());
    }

    /// The plan fingerprint changes for an ancestor mutation rather than
    /// only counts (upstream's second test).
    #[test]
    fn the_fingerprint_pins() {
        let plan = Plan::init(
            &[planning::Window { parents: &[-1, 0, 0], start: 63, capacity: 512 }],
            planning::Geometry::default(),
        )
        .unwrap();
        let before = fingerprint(&plan);
        let mut changed = Plan::init(
            &[planning::Window { parents: &[-1, 0, 0], start: 63, capacity: 512 }],
            planning::Geometry::default(),
        )
        .unwrap();
        changed.paths[2 * planning::PATH_WIDTH + 1] = 1;
        assert_ne!(before, fingerprint(&changed));
    }

    /// Upstream attention_test.zig:24: cache span includes padded head strides
    /// but no unused trailing padding. The test calls the pure arithmetic
    /// helper because safe Rust cannot make an undefined `Ref`; the same
    /// formula feeds `cache_bytes`.
    #[test]
    fn the_cache_span_includes_padded_head_strides_but_no_unused_trailing_padding() {
        let default = planning::Geometry::default();
        assert_eq!(28672, cache_bytes_shape(8, 4096, 8192, true, default));
        assert_eq!(53248, cache_bytes_shape(8, 4096, 8192, false, default));
        assert_eq!(16384, cache_bytes_shape(8, 0, 0, true, default));
        // geometry-general: a 32/2 one-Mac shape
        let wide = planning::Geometry {
            heads: 32,
            kv_heads: 2,
            ..planning::Geometry::default()
        };
        assert_eq!(8192, cache_bytes_shape(8, 0, 0, true, wide));
        assert_eq!(12288, cache_bytes_shape(8, 4096, 0, true, wide));
    }

    /// Upstream attention_test.zig:32: descriptor identity includes numeric
    /// geometry and limits still refuse new shaders.
    #[test]
    fn the_descriptor_identity_includes_numeric_geometry_and_limits_still_refuse_new_shaders() {
        let mut plan = Plan::init(
            &[planning::Window { parents: &[-1], start: 0, capacity: 8 }],
            planning::Geometry::default(),
        )
        .unwrap();
        let before = fingerprint(&plan);
        plan.geometry.heads = 20; // GQA 5: no shader build takes it
        assert_ne!(before, fingerprint(&plan));
        assert_eq!(
            Err(Error::TargetAttentionShape),
            valid_limits(&Limits {
                geometry: plan.geometry,
                ..Limits::default()
            })
        );
    }

    /// Port-added: shape hashing distinguishes valid non-27B geometry even
    /// when the tables are identical, and paired plans hash their mates
    /// while unpaired plans keep their hash (upstream attention_views.zig:17).
    #[test]
    fn the_fingerprint_hashes_non_default_shape_and_only_paired_mates() {
        let window = [planning::Window { parents: &[-1, 0], start: 0, capacity: 64 }];
        let default = Plan::init(&window, planning::Geometry::default()).unwrap();
        let narrow = Plan::init(
            &window,
            planning::Geometry {
                heads: 16,
                kv_heads: 4,
                ..planning::Geometry::default()
            },
        )
        .unwrap();
        assert_ne!(fingerprint(&default), fingerprint(&narrow));

        // unpaired plans ignore a mutated mates array
        let mut unpaired = Plan::init(&window, planning::Geometry::default()).unwrap();
        let before = fingerprint(&unpaired);
        unpaired.mates[0] = 7;
        assert_eq!(before, fingerprint(&unpaired));

        // paired plans include mates
        let tail = planning::Geometry {
            shared_prefix: false,
            ..planning::Geometry::default()
        };
        let mut paired = Plan::init(
            &[planning::Window {
                parents: &[-1, 0],
                start: 300,
                capacity: 1024,
            }],
            tail,
        )
        .unwrap();
        paired.pair(&[]);
        assert!(paired.pairs > 0);
        let before = fingerprint(&paired);
        paired.mates[0] = 9;
        assert_ne!(before, fingerprint(&paired));
    }

    fn test_gpu() -> Option<tensorfold_metal::Gpu> {
        tensorfold_metal::Gpu::open()
    }

    fn buffer(device: &Device, bytes: usize) -> Buffer {
        device.buffer_with_options(
            bytes,
            tensorfold_metal::MTLResourceOptions::StorageModeShared,
        )
    }

    fn test_geometry() -> planning::Geometry {
        planning::Geometry::default()
    }

    /// A valid mixed preprocess laid out in one buffer plus its output and
    /// the scratch/binding pieces checkCache inspects.
    struct Views {
        device: Device,
        big: Buffer,
        out: Ref,
        p_refs: PreprocessRefs,
        scratch: Scratch,
        binding: Binding,
        plan: Plan,
    }

    struct PreprocessRefs {
        qg: Ref,
        mixed: Ref,
        q_gain: Ref,
        k_gain: Ref,
        norm_q: Ref,
        norm_k: Ref,
        query: Ref,
        rotated_key: Ref,
        positions: Ref,
    }

    impl Views {
        fn build(rows: u32) -> Option<Views> {
            let gpu = test_gpu()?;
            let device = gpu.device().clone();
            let limits = Limits {
                rows,
                streams: 1,
                keys: 64,
                shared_prefix: true,
                geometry: test_geometry(),
            };
            let g = test_geometry();
            let qb = rows as usize * g.heads as usize * g.dim as usize * 2;
            let kb = rows as usize * g.kv_heads as usize * g.dim as usize * 2;
            let mixed_bytes = rows as usize * g.kv_heads as usize * g.dim as usize * 4;
            let gain = g.dim as usize * 2;
            let mut at = 0usize;
            let mut alloc = |bytes: usize, align: usize| {
                at = at.div_ceil(align) * align;
                let off = at;
                at += bytes;
                off
            };
            // layout order must keep every input disjoint from every output
            let off_qg = alloc(2 * qb, 16);
            let off_mixed = alloc(mixed_bytes, 16);
            let off_q_gain = alloc(gain, 16);
            let off_k_gain = alloc(gain, 16);
            let off_positions = alloc(rows as usize * 4, 16);
            let off_norm_q = alloc(qb, 16);
            let off_norm_k = alloc(kb, 16);
            let off_query = alloc(qb, 16);
            let off_rotated = alloc(kb, 16);
            let off_out = alloc(qb, 16);
            let big = buffer(&device, at.max(16));
            let p_refs = PreprocessRefs {
                qg: Ref { buffer: big.clone(), offset: off_qg },
                mixed: Ref { buffer: big.clone(), offset: off_mixed },
                q_gain: Ref { buffer: big.clone(), offset: off_q_gain },
                k_gain: Ref { buffer: big.clone(), offset: off_k_gain },
                norm_q: Ref { buffer: big.clone(), offset: off_norm_q },
                norm_k: Ref { buffer: big.clone(), offset: off_norm_k },
                query: Ref { buffer: big.clone(), offset: off_query },
                rotated_key: Ref { buffer: big.clone(), offset: off_rotated },
                positions: Ref { buffer: big.clone(), offset: off_positions },
            };
            let scratch = Scratch::init(&device, limits).ok()?;
            let binding = Binding::init(&device, limits).ok()?;
            let plan = Plan::init(
                &[planning::Window { parents: &[-1; 1], start: 0, capacity: 16 }],
                g,
            )
            .ok()?;
            Some(Views {
                device,
                out: Ref { buffer: big.clone(), offset: off_out },
                big,
                p_refs,
                scratch,
                binding,
                plan,
            })
        }

        fn preprocess(&self, rows: u32, g: planning::Geometry) -> Preprocess<'_> {
            Preprocess {
                qg: &self.p_refs.qg,
                mixed: &self.p_refs.mixed,
                q_gain: &self.p_refs.q_gain,
                k_gain: &self.p_refs.k_gain,
                norm_q: &self.p_refs.norm_q,
                norm_k: &self.p_refs.norm_k,
                query: &self.p_refs.query,
                rotated_key: &self.p_refs.rotated_key,
                positions: &self.p_refs.positions,
                rows,
                eps: 1e-6,
                theta: 1e7,
                h_end: 0,
                w_end: 0,
                plane: 0,
                geometry: g,
                key_row_stride: 0,
                key: None,
                value: None,
            }
        }
    }

    /// Port-added host walks: `check` accepts a geometry-valid preprocess and
    /// refuses mismatched key/value pair, bad rows/eps/theta, M-RoPE plane
    /// below rows and aliasing outputs (attention_prepare_views.zig:11).
    #[test]
    fn check_validates_preprocess_views_geometry_and_aliases() {
        let Some(views) = Views::build(1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let g = test_geometry();
        let p = views.preprocess(1, g);
        check(&p).unwrap();

        let mut bad = views.preprocess(1, g);
        bad.key = Some(&views.p_refs.qg);
        assert_eq!(Err(Error::TargetAttentionShape), check(&bad));

        let mut bad = views.preprocess(1, g);
        bad.rows = 0;
        assert_eq!(Err(Error::TargetAttentionShape), check(&bad));

        let mut bad = views.preprocess(1, g);
        bad.eps = 0.0;
        assert_eq!(Err(Error::TargetAttentionShape), check(&bad));

        let mut bad = views.preprocess(1, g);
        bad.theta = f64::NAN;
        assert_eq!(Err(Error::TargetAttentionShape), check(&bad));

        let mut bad = views.preprocess(1, g);
        bad.h_end = 1;
        bad.plane = 0;
        assert_eq!(Err(Error::TargetAttentionShape), check(&bad));

        let mut bad = views.preprocess(1, g);
        bad.geometry.heads = 20;
        assert_eq!(Err(Error::TargetAttentionShape), check(&bad));

        // an output aliasing an input refuses
        let mut aliased = views.preprocess(1, g);
        aliased.query = &views.p_refs.qg;
        assert_eq!(Err(Error::AttentionAlias), check(&aliased));

        // out of bounds refuses
        let mut bad = views.preprocess(1, g);
        let past_end = Ref {
            buffer: Buffer::clone(&views.big),
            offset: views.big.len(),
        };
        bad.norm_q = &past_end;
        assert_eq!(Err(Error::AttentionBuffer), check(&bad));
        let _ = &views.device;
    }

    /// Port-added host walk: `checkCache` accepts the direct mixed layout and
    /// refuses legacy key/value, row/geometry mismatch and non-paged cache
    /// overlap (attention_prepare_views.zig:41).
    #[test]
    fn check_cache_validates_direct_layout_and_cache_overlap() {
        let Some(views) = Views::build(1) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let g = test_geometry();
        let p = views.preprocess(1, g);
        check_cache(&p, &views.scratch, &views.binding, &views.plan, &[], &views.out).unwrap();

        let mut legacy = views.preprocess(1, g);
        legacy.key = Some(&views.p_refs.qg);
        legacy.value = Some(&views.p_refs.norm_q);
        assert_eq!(
            Err(Error::TargetAttentionShape),
            check_cache(&legacy, &views.scratch, &views.binding, &views.plan, &[], &views.out)
        );

        let other_rows = Plan::init(
            &[planning::Window { parents: &[-1, 0], start: 0, capacity: 16 }],
            g,
        )
        .unwrap();
        assert_eq!(
            Err(Error::TargetAttentionShape),
            check_cache(
                &p,
                &views.scratch,
                &views.binding,
                &other_rows,
                &[],
                &views.out
            )
        );

        // a cache overlapping an operand refuses; a paged cache's arena
        // treats any operand in its keys/values buffer as an alias
        let capacity = 1u32;
        let bytes = cache_bytes_shape(capacity, 0, 0, true, g);
        let near = Ref {
            buffer: views.big.clone(),
            offset: 0,
        };
        let alias_cache = Cache {
            keys: near.clone(),
            values: Ref {
                buffer: buffer(&views.device, bytes.max(16)),
                offset: 0,
            },
            capacity,
            key_stride: 0,
            value_stride: 0,
            pages: None,
        };
        assert_eq!(
            Err(Error::AttentionAlias),
            check_cache(
                &p,
                &views.scratch,
                &views.binding,
                &views.plan,
                &[alias_cache],
                &views.out
            )
        );
        let paged = Cache {
            keys: near.clone(),
            values: Ref {
                buffer: buffer(&views.device, 16),
                offset: 0,
            },
            capacity,
            key_stride: 0,
            value_stride: 0,
            pages: Some(Pages {
                table: Ref {
                    buffer: buffer(&views.device, 16),
                    offset: 0,
                },
                page_bytes: 256,
            }),
        };
        assert_eq!(
            Err(Error::AttentionAlias),
            apart(&paged, g, &near, 8)
        );
        let elsewhere = Ref {
            buffer: buffer(&views.device, 64),
            offset: 0,
        };
        apart(&paged, g, &elsewhere, 8).unwrap();
        let _ = views.scratch.bytes();
    }

    /// Port-added host walk: `apart` validates non-paged cache spans with
    /// geometry-general cacheBytes and accepts operands outside them
    /// (attention_views.zig:37).
    #[test]
    fn apart_checks_non_paged_cache_spans_generalized_by_geometry() {
        let Some(gpu) = test_gpu() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let device = gpu.device();
        let g = test_geometry();
        let key_bytes = cache_bytes_shape(1, 0, 0, true, g);
        let value_bytes = cache_bytes_shape(1, 0, 0, false, g);
        let keys_buf = buffer(device, key_bytes + 64);
        let values_buf = buffer(device, value_bytes + 64);
        let cache = Cache {
            keys: Ref { buffer: keys_buf, offset: 0 },
            values: Ref { buffer: values_buf.clone(), offset: 0 },
            capacity: 1,
            key_stride: 0,
            value_stride: 0,
            pages: None,
        };
        let overlap = Ref {
            buffer: cache.keys.buffer.clone(),
            offset: key_bytes - 8,
        };
        assert_eq!(key_bytes, cache_bytes(&cache, true, g));
        assert_eq!(value_bytes, cache_bytes(&cache, false, g));
        assert_eq!(Err(Error::AttentionAlias), apart(&cache, g, &overlap, 16));
        let beyond = Ref {
            buffer: cache.keys.buffer.clone(),
            offset: key_bytes,
        };
        apart(&cache, g, &beyond, 16).unwrap();
        let values_overlap = Ref {
            buffer: values_buf,
            offset: 0,
        };
        assert_eq!(
            Err(Error::AttentionAlias),
            apart(&cache, g, &values_overlap, 16)
        );
        let other = Ref {
            buffer: buffer(device, 32),
            offset: 0,
        };
        apart(&cache, g, &other, 16).unwrap();
    }

    /// Port-added: `key_stride`/`keyBytes` follow the geometry and explicit
    /// pitch, including the mixed interleaved K/V span (attention_views.zig:46).
    #[test]
    fn key_stride_and_key_bytes_follow_geometry_and_pitch() {
        let Some(views) = Views::build(2) else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let g = test_geometry();
        let mut p = views.preprocess(2, g);
        assert_eq!(2 * 4 * 256, key_stride(&p));
        // mixed interleaved K/V: rows * kv_heads * dim * 4 bytes
        assert_eq!(2 * 4 * 256 * 4, key_bytes(&p));
        p.key_row_stride = 2048;
        assert_eq!(2048, key_stride(&p));
        assert_eq!((2048 + 4 * 256) * 2, key_bytes(&p));
        let wide = planning::Geometry {
            heads: 32,
            kv_heads: 2,
            ..g
        };
        let p = views.preprocess(2, wide);
        assert_eq!(2 * 2 * 256, key_stride(&p));
        assert_eq!(2 * 2 * 256 * 4, key_bytes(&p));
    }
}
