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

/// One stream's attention cache (upstream attention.zig:8  Cache).
#[derive(Clone)]
pub struct Cache {
    pub keys: Ref,
    pub values: Ref,
    pub capacity: u32,
    pub key_stride: u32,
    pub value_stride: u32,
}

/// A borrowed buffer reference (upstream projection.zig's Ref).
#[derive(Clone)]
pub struct Ref {
    pub buffer: Buffer,
    pub offset: usize,
}

impl Ref {
    fn span_aligned(&self, bytes: usize, alignment: usize) -> Result<(), Error> {
        if self.offset > self.buffer.len()
            || bytes > self.buffer.len() - self.offset
            || self.offset % alignment != 0
        {
            return Err(Error::AttentionBuffer);
        }
        Ok(())
    }
    fn span(&self, bytes: usize) -> Result<(), Error> {
        self.span_aligned(bytes, 2)
    }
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

/// The attention's limits (upstream attention.zig:11  Limits).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub rows: u32,
    pub streams: u32,
    pub keys: u32,
    pub shared_prefix: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { rows: 128, streams: 8, keys: 32768, shared_prefix: true }
    }
}

fn valid_limits(limits: &Limits) -> Result<(), Error> {
    if limits.rows == 0
        || limits.rows > 128
        || limits.streams == 0
        || limits.streams > 8
        || limits.keys == 0
        || limits.keys > i32::MAX as u32 / 256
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
        {
            return Err(Error::AttentionLimits);
        }
        let mut meta = plan.meta;
        let mut table = vec![CachePtrs { keys: 0, values: 0 }; 8];
        for (i, cache) in caches.iter().enumerate() {
            let at = 8 + i * 12;
            let start = meta[at + 4] as u32;
            let rows = meta[at + 2] as u32;
            if cache.capacity == 0
                || cache.capacity > i32::MAX as u32 / 256
                || start as u64 + rows as u64 > cache.capacity as u64
            {
                return Err(Error::AttentionCapacity);
            }
            let ks = if cache.key_stride == 0 {
                cache.capacity * 256
            } else {
                cache.key_stride
            };
            let vs = if cache.value_stride == 0 {
                cache.capacity * 256
            } else {
                cache.value_stride
            };
            if (ks as u64) < cache.capacity as u64 * 256
                || (vs as u64) < cache.capacity as u64 * 256
                || ks > i32::MAX as u32
                || vs > i32::MAX as u32
            {
                return Err(Error::AttentionCacheStride);
            }
            cache.keys.span_aligned(cache_bytes(cache, true), 16)?;
            cache.values.span_aligned(cache_bytes(cache, false), 16)?;
            disjoint(
                &cache.keys,
                cache_bytes(cache, true),
                &cache.values,
                cache_bytes(cache, false),
            )?;
            for prior in caches.iter().take(i) {
                for key in [true, false] {
                    for prior_key in [true, false] {
                        disjoint(
                            if key { &cache.keys } else { &cache.values },
                            cache_bytes(cache, key),
                            if prior_key { &prior.keys } else { &prior.values },
                            cache_bytes(prior, prior_key),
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
        self.check_caches(caches)?;
        for (i, cache) in caches.iter().enumerate() {
            let at = 8 + i * 12;
            if plan.meta[at + 4] as u64 + plan.meta[at + 2] as u64 > cache.capacity as u64 {
                return Err(Error::AttentionCapacity);
            }
        }
        Ok(())
    }

    fn check_caches(&self, caches: &[Cache]) -> Result<(), Error> {
        let Some(_) = self.uploaded else {
            return Err(Error::AttentionNotUploaded);
        };
        if caches.len() != self.streams as usize {
            return Err(Error::AttentionNotUploaded);
        }
        for (i, cache) in caches.iter().enumerate() {
            if cache.capacity == 0
                || cache.capacity > i32::MAX as u32 / 256
                || cache.keys.buffer.inner.gpu_address() + cache.keys.offset as u64
                    != self.pointers[i].keys
                || cache.values.buffer.inner.gpu_address() + cache.values.offset as u64
                    != self.pointers[i].values
            {
                return Err(Error::AttentionNotUploaded);
            }
            let ks = if cache.key_stride == 0 {
                cache.capacity * 256
            } else {
                cache.key_stride
            };
            let vs = if cache.value_stride == 0 {
                cache.capacity * 256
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

fn fingerprint(plan: &Plan) -> [u8; 32] {
    let mut hash = Sha256::new();
    for w in plan.meta {
        hash.update(w.to_le_bytes());
    }
    for values in [&plan.tile_stream, &plan.q_rows, &plan.nodes, &plan.paths, &plan.positions] {
        for v in values {
            hash.update(v.to_le_bytes());
        }
    }
    hash.finalize().into()
}

fn cache_bytes(cache: &Cache, key: bool) -> usize {
    let requested = if key { cache.key_stride } else { cache.value_stride };
    let stride: usize = if requested == 0 {
        cache.capacity as usize * 256
    } else {
        requested as usize
    };
    (3 * stride + cache.capacity as usize * 256) * 2
}

fn disjoint(a: &Ref, an: usize, b: &Ref, bn: usize) -> Result<(), Error> {
    if std::ptr::eq(&a.buffer.inner, &b.buffer.inner)
        && a.offset < b.offset + bn
        && b.offset < a.offset + an
    {
        return Err(Error::AttentionAlias);
    }
    Ok(())
}

/// The preprocess's refs (upstream attention.zig:169  Preprocess).
pub struct Preprocess<'a> {
    pub qg: &'a Ref,
    pub key: &'a Ref,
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
    /// preprocess).
    pub fn preprocess(&self, e: &Encoder<'_>, p: &Preprocess<'_>) -> Result<(), Error> {
        if p.rows == 0
            || p.rows > 128
            || !p.eps.is_finite()
            || p.eps <= 0.0
            || !p.theta.is_finite()
            || p.theta <= 0.0
        {
            return Err(Error::TargetAttentionShape);
        }
        p.qg.span(p.rows as usize * 12288 * 2)?;
        p.key.span(p.rows as usize * 1024 * 2)?;
        p.q_gain.span(256 * 2)?;
        p.k_gain.span(256 * 2)?;
        p.norm_q.span(p.rows as usize * 6144 * 2)?;
        p.norm_k.span(p.rows as usize * 1024 * 2)?;
        p.query.span(p.rows as usize * 6144 * 2)?;
        p.rotated_key.span(p.rows as usize * 1024 * 2)?;
        p.positions.span_aligned(p.rows as usize * 4, 4)?;
        let outputs = [
            (&p.norm_q, p.rows as usize * 6144 * 2),
            (&p.norm_k, p.rows as usize * 1024 * 2),
            (&p.query, p.rows as usize * 6144 * 2),
            (&p.rotated_key, p.rows as usize * 1024 * 2),
        ];
        let inputs = [
            (&p.qg, p.rows as usize * 12288 * 2),
            (&p.key, p.rows as usize * 1024 * 2),
            (&p.q_gain, 512),
            (&p.k_gain, 512),
            (&p.positions, p.rows as usize * 4),
        ];
        for (i, dst) in outputs.iter().enumerate() {
            for src in &inputs {
                disjoint(dst.0, dst.1, src.0, src.1)?;
            }
            for prior in &outputs[..i] {
                disjoint(dst.0, dst.1, prior.0, prior.1)?;
            }
        }
        e.set_pipeline(&self.io[7]);
        e.set_buffer(&p.qg.buffer, p.qg.offset, 0);
        e.set_buffer(&p.q_gain.buffer, p.q_gain.offset, 1);
        let head = glue::Head {
            width: 256,
            rows: p.rows * 24,
            stride: 512,
            activation: glue::Float::Bf16,
            gain: glue::Float::Bf16,
            eps: p.eps,
        };
        e.set_value(&head, 2);
        e.set_buffer(&p.norm_q.buffer, p.norm_q.offset, 3);
        e.dispatch_groups(((p.rows * 24) as u64, 1, 1), (64, 1, 1));
        e.set_pipeline(&self.io[7]);
        e.set_buffer(&p.key.buffer, p.key.offset, 0);
        e.set_buffer(&p.k_gain.buffer, p.k_gain.offset, 1);
        let head = glue::Head {
            width: 256,
            rows: p.rows * 4,
            stride: 256,
            activation: glue::Float::Bf16,
            gain: glue::Float::Bf16,
            eps: p.eps,
        };
        e.set_value(&head, 2);
        e.set_buffer(&p.norm_k.buffer, p.norm_k.offset, 3);
        e.dispatch_groups(((p.rows * 4) as u64, 1, 1), (64, 1, 1));
        e.barrier();
        for (x, y, heads) in [(&p.norm_q, &p.query, 24u32), (&p.norm_k, &p.rotated_key, 4u32)] {
            e.set_pipeline(&self.io[8]);
            e.set_buffer(&x.buffer, x.offset, 0);
            e.set_buffer(&p.positions.buffer, p.positions.offset, 1);
            let rope = glue::Rope {
                width: 256,
                heads,
                rows: p.rows,
                rotary: 64,
                activation: glue::Float::Bf16,
                theta: p.theta as f32,
            };
            e.set_value(&rope, 2);
            e.set_buffer(&y.buffer, y.offset, 3);
            e.dispatch((256, heads as u64, p.rows as u64), (32, 1, 1));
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
        scratch.check(plan)?;
        binding.check(plan, caches)?;
        q.span_aligned(plan.rows as usize * 6144 * 2, 16)?;
        k.span(plan.rows as usize * 1024 * 2)?;
        v.span(plan.rows as usize * 1024 * 2)?;
        out.span(plan.rows as usize * 6144 * 2)?;
        if let Some(gate) = raw_gate {
            gate.span(plan.rows as usize * 12288 * 2)?;
            disjoint(
                out,
                plan.rows as usize * 6144 * 2,
                gate,
                plan.rows as usize * 12288 * 2,
            )?;
        }
        let operands = [
            (q, plan.rows as usize * 6144 * 2),
            (k, plan.rows as usize * 1024 * 2),
            (v, plan.rows as usize * 1024 * 2),
            (out, plan.rows as usize * 6144 * 2),
        ];
        for cache in caches {
            for (ref_, bytes) in &operands {
                disjoint(&cache.keys, cache_bytes(cache, true), ref_, *bytes)?;
                disjoint(&cache.values, cache_bytes(cache, false), ref_, *bytes)?;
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
            heads: 24,
            kv_heads: 4,
            dim: 256,
            group: 6,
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
            (256, 4, plan.rows as u64),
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
            (256, args.packed_rows as u64, 4),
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
                width: 256,
                heads: 24,
                rows: plan.rows,
                activation: glue::Float::Bf16,
            };
            e.set_value(&element, 2);
            e.set_buffer(&out.buffer, out.offset, 3);
            e.dispatch((256, 24, plan.rows as u64), (32, 1, 1));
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
        binding.check_caches(caches)?;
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
}
