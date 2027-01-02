//! One command buffer verifies every layer; cache publication waits for the
//! accepted path.
//!
//! Port of `zig/src/families/qwen27/decode_round.zig` (362 lines) — the
//! Runner over the pool, the attention and the taps. macOS-gated. The
//! device-keep path (`keepDevice`/`completeDeviceKeep`) rides core's
//! tree_commit_gpu (Phase 3, unported); the profile seam is Phase 3 like
//! the other families'.
//!
//! The port's raw-pointer bridge (upstream aliases `r.model` into the
//! Stages and `r` into the hooks): the Runner holds `*mut Model`, and the
//! mixer's hook closures re-take the runner through `*mut Runner` for the
//! walk's duration. The Runner owns the model (the caller's Box) and the
//! encode runs strictly inside `verify_impl`.

#![cfg(target_os = "macos")]

use sha2::{Digest, Sha256};
use tensorfold_core::segments::{self, Lane, SegWait, SegmentsHooks};
use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::sync::{CommandBuffer, OwnedPass};
use tensorfold_metal::{Buffer, Device, Encoder, MTLResourceOptions};

use crate::attention as attn;
use crate::attention_plan as attn_plan;
use crate::forward::{self, Head, HookResult};
use crate::gdn_contract as abi;
use crate::gdn_hook;
use crate::gdn_plan::Plan as GdnPlan;
use crate::gdn_pool_gpu::{DevicePlan, Metadata, Pool};
use crate::gpu_frame::{Field, Frame};
use crate::gpu_weights::{self, Gdn};
use crate::model::Model;
use crate::round_plan::Round;
use crate::simd_attention;
use crate::taps::Taps;

/// Why a round refused (upstream decode_round.zig's error set, plus the
/// walks' mapped refusals).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadRoundCapacity,
    RoundNotReady,
    CachePositionDiffers,
    NotAcceptedChain,
    AttentionStreams,
    RoundGpuFailure,
    BadPlan,
    BadKernelSource,
    BadGpuInit,
    BadFrame,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadRoundCapacity => "the round's capacity does not fit the frame",
            Error::RoundNotReady => "the runner is not ready for this round",
            Error::CachePositionDiffers => "a stream's cache position differs from the window",
            Error::NotAcceptedChain => "the round's rows are not an accepted chain",
            Error::AttentionStreams => "the round has too many windows for the attention",
            Error::RoundGpuFailure => "the round's command buffer failed",
            Error::BadPlan => "the round's plans refused",
            Error::BadKernelSource => "the attention source refused to compile",
            Error::BadGpuInit => "the round's GPU pieces refused to init",
            Error::BadFrame => "the frame refused the round's rows",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// Layers a verify encodes before committing them, so the GPU starts while
/// the CPU encodes the rest (upstream decode_round.zig:9  commit_every).
pub const COMMIT_EVERY: usize = 4;

/// The decode round's runner (upstream decode_round.zig:11  Runner).
pub struct Runner {
    /// the caller's model, alive through every round (the port's bridge)
    model: *mut Model,
    gdn: Pool,
    attention: attn::Attention,
    scratch: attn::Scratch,
    bindings: Vec<attn::Binding>,
    caches: Vec<attn::Cache>,
    /// Reused cache-handle vector for the per-layer attention hook.
    cache_scratch: Vec<attn::Cache>,
    linear_index: Vec<u32>,
    attention_index: Vec<u32>,
    offsets: Vec<u32>,
    /// the scratch caches' buffers (the pool's own drop order; the port
    /// keeps them alive with the runner)
    #[allow(dead_code)]
    // upstream's owned list frees in deinit; the port drops with the runner
    owned: Vec<Buffer>,
    taps: Taps,
    slots: u32,
    capacity: u32,
    active: Option<[u8; 32]>,
    failed: bool,
    capture_taps: bool,
    accepted_chain: bool,
    last_gpu_seconds: f64,
    /// the walk's plans, set through verify_impl (upstream's ?*const)
    current_round: *const Round,
    current_gdn: *const GdnPlan,
    current_attention: *const attn::Plan,
}

impl Runner {
    /// The model rides the port's raw-pointer bridge (upstream passes
    /// `*Model`; the caller's Box owns it through the runner's life).
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // upstream's *Model signature
    pub fn init(model: *mut Model, slots: u32, capacity: u32) -> Result<Runner, Error> {
        let m = unsafe { &*model };
        if slots == 0 || slots > 8 || capacity == 0 || m.frame.capacity % 16 != 0 {
            return Err(Error::BadRoundCapacity);
        }
        let mut linear_index = vec![u32::MAX; m.config.layers];
        let mut attention_index = vec![u32::MAX; m.config.layers];
        let mut ng: u32 = 0;
        let mut na: u32 = 0;
        for block in 0..m.config.layers {
            if m.config.kind(block) == crate::config::Kind::Linear {
                linear_index[block] = ng;
                ng += 1;
            } else {
                attention_index[block] = na;
                na += 1;
            }
        }
        let shape = abi::Shape::init(m.config.clone()).map_err(|_| Error::BadPlan)?;
        let pool = Pool::init(
            &m.device,
            shape,
            ng as usize,
            slots as usize,
            m.frame.capacity as usize,
        )
        .map_err(|_| Error::BadGpuInit)?;
        let units = m.device.tensor_units();
        // before M5 the tail attention reads its tensor-op results in the
        // simdgroup-matrix layout (simd_attention.zig)
        if !units {
            simd_attention::check(&m.device, &m.queue).map_err(|_| Error::BadGpuInit)?;
        }
        let text = simd_attention::library(units).map_err(|_| Error::BadKernelSource)?;
        // the KV-group defines the kernel reads (simd_attention.zig:98)
        let group =
            u32::try_from(m.config.heads / m.config.kv_heads).map_err(|_| Error::BadPlan)?;
        let kv_heads = u32::try_from(m.config.kv_heads).map_err(|_| Error::BadPlan)?;
        let text = simd_attention::grouped(&text, group, kv_heads);
        let library = Library::from_source(&m.device, &text, CompileOptions::mlx())
            .map_err(|_| Error::BadKernelSource)?;
        let attention =
            attn::Attention::init(&m.device, &library, units).map_err(|_| Error::BadGpuInit)?;
        let limits = attn::Limits {
            rows: m.frame.capacity,
            streams: slots,
            keys: capacity,
            shared_prefix: m.device.tensor_units(),
            geometry: attn_plan::Geometry {
                shared_prefix: m.device.tensor_units(),
                ..attn_plan::Geometry::default()
            },
        };
        let mut scratch = attn::Scratch::init(&m.device, limits).map_err(|_| Error::BadGpuInit)?;
        let _ = &mut scratch;
        let mut bindings: Vec<attn::Binding> = Vec::with_capacity(na as usize);
        for _ in 0..na {
            bindings.push(attn::Binding::init(&m.device, limits).map_err(|_| Error::BadGpuInit)?);
        }
        let mut caches: Vec<attn::Cache> = Vec::with_capacity(na as usize * slots as usize);
        let mut owned: Vec<Buffer> = Vec::new();
        let bytes = capacity as usize * m.config.kv_dim() * 2;
        for _ in 0..na * slots {
            let key = allocation(&m.device, &mut owned, bytes);
            let value = allocation(&m.device, &mut owned, bytes);
            caches.push(attn::Cache {
                keys: attn::Ref {
                    buffer: key,
                    offset: 0,
                },
                values: attn::Ref {
                    buffer: value,
                    offset: 0,
                },
                capacity,
                key_stride: 0,
                value_stride: 0,
                pages: None,
            });
        }
        let offsets = vec![0u32; slots as usize];
        let taps = Taps::init(&m.device, m.frame.capacity, m.config.hidden as u32)
            .map_err(|_| Error::BadGpuInit)?;
        Ok(Runner {
            model,
            gdn: pool,
            attention,
            scratch,
            bindings,
            caches,
            cache_scratch: Vec::with_capacity(slots as usize),
            linear_index,
            attention_index,
            offsets,
            owned,
            taps,
            slots,
            capacity,
            active: None,
            failed: false,
            capture_taps: false,
            accepted_chain: false,
            last_gpu_seconds: 0.0,
            current_round: std::ptr::null(),
            current_gdn: std::ptr::null(),
            current_attention: std::ptr::null(),
        })
    }

    // the trace seam rides upstream's gpu_profile (Phase 3, dropped)

    pub fn verify(&mut self, round: &Round) -> Result<(), Error> {
        self.verify_head(round, Head::All)
    }

    /// Prompt chunks may skip nonfinal logits or project just their last
    /// row, using the identical lane math (upstream decode_round.zig:133
    /// verifyHead).
    pub fn verify_head(&mut self, round: &Round, head: Head) -> Result<(), Error> {
        self.verify_impl(round, head, false)
    }

    /// Ordinary decode and prompt: every chain row is kept, no snapshots or
    /// replay; a GPU failure ends the runner (upstream decode_round.zig:138
    /// advance).
    pub fn advance(&mut self, round: &Round, head: Head) -> Result<(), Error> {
        self.verify_impl(round, head, true)
    }

    fn verify_impl(&mut self, round: &Round, head: Head, accepted: bool) -> Result<(), Error> {
        let capacity = unsafe { (*self.model).frame.capacity } as usize;
        if self.failed || self.active.is_some() || round.ids.len() > capacity {
            return Err(Error::RoundNotReady);
        }
        for (slot, window) in round.slots.iter().zip(round.windows.iter()) {
            if *slot >= self.slots || self.offsets[*slot as usize] != window.start {
                return Err(Error::CachePositionDiffers);
            }
        }
        // upstream aliases one accepted_rows array; the port builds each
        // window's path as its own rows in order (the same values)
        let mut accepted_paths: Vec<Vec<u32>> = vec![Vec::new(); round.windows.len()];
        let mut accepted_rows = [0u32; 128];
        if accepted {
            for (w, (window, first)) in round.windows.iter().zip(round.firsts.iter()).enumerate() {
                for (row, &parent) in window.parents.iter().enumerate() {
                    let expected = if row == 0 { -1 } else { row as i32 - 1 };
                    if parent != expected {
                        return Err(Error::NotAcceptedChain);
                    }
                    accepted_rows[*first as usize + row] = row as u32;
                    accepted_paths[w].push(row as u32);
                }
            }
        }
        let paths: Vec<&[u32]> = accepted_paths.iter().map(|p| p.as_slice()).collect();
        self.accepted_chain = accepted;
        let params = self.params(round.ids.len())?;
        let recurrent = round
            .recurrent(&params, &paths)
            .map_err(|_| Error::BadPlan)?;
        let attention_plan = self.attention_plan(round)?;
        unsafe {
            (*self.model)
                .frame
                .set_rows(&round.ids, &round.feed_positions)
                .map_err(|_| Error::BadFrame)?;
        }
        self.scratch
            .upload(&attention_plan)
            .map_err(|_| Error::BadPlan)?;
        self.current_round = round;
        self.current_gdn = &recurrent;
        self.current_attention = &attention_plan;
        let runner_ptr: *mut Runner = self;
        let gpu = unsafe { (*self.model).device.clone() };
        let queues = unsafe { [(*self.model).queue.clone()] };
        let mut hooks = StagesAdapter {
            runner: runner_ptr,
            rows: round.ids.len() as u32,
            head,
            gdn: Some(gdn_fn(runner_ptr)),
            attention: Some(attention_fn(runner_ptr)),
            tap: if self.capture_taps {
                Some(tap_fn(runner_ptr))
            } else {
                None
            },
            stages: None,
        };
        let result = segments::run_committing(
            &gpu,
            &queues,
            unsafe { (*self.model).config.layers },
            false, // upstream's .concurrent
            &mut hooks,
            COMMIT_EVERY,
        );
        self.current_round = std::ptr::null();
        self.current_gdn = std::ptr::null();
        self.current_attention = std::ptr::null();
        self.accepted_chain = false;
        let gpu = result.map_err(|_| {
            self.failed = true;
            Error::BadGpuInit
        })?;
        self.last_gpu_seconds = gpu;
        // the ANE share's drain rides ane_mlp (Phase 3)
        if self.capture_taps {
            self.taps.complete().map_err(|_| Error::BadPlan)?;
        }
        if accepted {
            for (slot, window) in round.slots.iter().zip(round.windows.iter()) {
                self.offsets[*slot as usize] = window.start + window.parents.len() as u32;
            }
        } else {
            self.active = Some(fingerprint(round));
        }
        Ok(())
    }

    /// The verified round's keep over the host paths (upstream
    /// decode_round.zig:159  keep).
    pub fn keep(&mut self, round: &Round, paths: &[&[u32]]) -> Result<(), Error> {
        let active = self.active.ok_or(Error::RoundNotReady)?;
        if self.failed || active != fingerprint(round) {
            return Err(Error::RoundNotReady);
        }
        let params = self.params(round.ids.len())?;
        let recurrent = round
            .recurrent(&params, paths)
            .map_err(|_| Error::BadPlan)?;
        let attention_plan = self.attention_plan(round)?;
        let queue = unsafe { (*self.model).queue.clone() };
        let cb = CommandBuffer::from_queue(&queue);
        let pass = OwnedPass::compute(cb.clone());
        let e = pass.encoder();
        let mut gi: usize = 0;
        let mut ai: usize = 0;
        let layers = unsafe { (*self.model).weights.layers.len() };
        for index in 0..layers {
            let mixer = unsafe {
                let m: &Model = &*self.model;
                &m.weights.layers[index].mixer
            };
            match mixer {
                gpu_weights::Mixer::Linear(_) => {
                    let metadata = self.metadata();
                    let plan = DevicePlan {
                        host: &recurrent,
                        metadata,
                    };
                    self.gdn.commit(gi, &plan, &e).map_err(|_| Error::BadPlan)?;
                    gi += 1;
                }
                gpu_weights::Mixer::Attention(_) => {
                    let caches = self.layer_caches(ai, round);
                    let kept = self.bindings[ai]
                        .upload_keep(&attention_plan, &caches, paths)
                        .map_err(|_| Error::BadPlan)?;
                    self.attention
                        .keep(&e, &self.scratch, &self.bindings[ai], kept, &caches)
                        .map_err(|_| Error::BadPlan)?;
                    ai += 1;
                }
            }
        }
        pass.end();
        cb.commit();
        cb.wait();
        if cb.failure().is_some() {
            self.failed = true;
            return Err(Error::RoundGpuFailure);
        }
        for ((slot, window), path) in round
            .slots
            .iter()
            .zip(round.windows.iter())
            .zip(paths.iter())
        {
            self.offsets[*slot as usize] = window.keep(path).map_err(|_| Error::BadPlan)?.length;
        }
        self.active = None;
        Ok(())
    }

    /// A validated single-window round consumes authoritative GPU keep
    /// metadata without host path selection (upstream decode_round.zig:196
    /// keepDevice).
    pub fn keep_device(
        &mut self,
        round: &Round,
        e: &Encoder<'_>,
        ops: &tensorfold_core::tree_commit_gpu::Ops,
        result: &tensorfold_core::tree_commit_gpu::Ref<'_>,
    ) -> Result<(), Error> {
        let active = self.active.ok_or(Error::RoundNotReady)?;
        if self.failed
            || round.windows.len() != 1
            || round.ids.len() > 16
            || active != fingerprint(round)
        {
            return Err(Error::RoundNotReady);
        }
        let params = self.params(round.ids.len())?;
        let empty: [&[u32]; 1] = [&[]];
        let recurrent = round
            .recurrent(&params, &empty)
            .map_err(|_| Error::BadPlan)?;
        let attention_plan = self.attention_plan(round)?;
        let metadata = self.metadata();
        metadata.upload(&recurrent).map_err(|_| Error::BadPlan)?;
        let p = tensorfold_core::tree_commit_gpu::Meta {
            rows: round.ids.len() as u32,
            slot: round.slots[0],
        };
        let keep_ref = tensorfold_core::tree_commit_gpu::Ref {
            buf: &metadata.keeps.buffer,
            off: metadata.keeps.offset,
        };
        let rows = tensorfold_core::tree_commit_gpu::Ref {
            buf: &metadata.kept_rows.buffer,
            off: metadata.kept_rows.offset,
        };
        ops.metadata(e, result, &keep_ref, &rows, None, p)
            .map_err(|_| Error::BadPlan)?;
        e.barrier();
        let plan = crate::gdn_pool_gpu::DevicePlan {
            host: &recurrent,
            metadata: metadata.clone(),
        };
        for gi in 0..self.gdn.budget.layers {
            self.gdn
                .commit_scan(gi, &plan, e)
                .map_err(|_| Error::BadPlan)?;
        }
        e.barrier();
        for gi in 0..self.gdn.budget.layers {
            self.gdn
                .commit_publish(gi, &plan, e)
                .map_err(|_| Error::BadPlan)?;
        }
        e.barrier();
        let mut ai = 0usize;
        let layers = unsafe { (*self.model).weights.layers.len() };
        for index in 0..layers {
            let mixer = unsafe {
                let m: &Model = &*self.model;
                &m.weights.layers[index].mixer
            };
            match mixer {
                gpu_weights::Mixer::Linear(_) => {}
                gpu_weights::Mixer::Attention(_) => {
                    let caches = self.layer_caches(ai, round);
                    self.bindings[ai]
                        .admit_device_keep(&attention_plan, &caches, p.rows)
                        .map_err(|_| Error::BadPlan)?;
                    let map = self.bindings[ai].get(attn::BindingField::KeepMap);
                    ops.metadata(
                        e,
                        result,
                        &keep_ref,
                        &rows,
                        Some(&tensorfold_core::tree_commit_gpu::Ref {
                            buf: &map.buffer,
                            off: map.offset,
                        }),
                        p,
                    )
                    .map_err(|_| Error::BadPlan)?;
                    e.barrier();
                    self.attention
                        .keep(e, &self.scratch, &self.bindings[ai], p.rows, &caches)
                        .map_err(|_| Error::BadPlan)?;
                    ai += 1;
                }
            }
        }
        Ok(())
    }

    /// The device keep's completion over the accepted path (upstream
    /// decode_round.zig:221  completeDeviceKeep).
    pub fn complete_device_keep(&mut self, round: &Round, path: &[u32]) -> Result<(), Error> {
        let active = self.active.ok_or(Error::RoundNotReady)?;
        if self.failed
            || round.windows.is_empty()
            || path.is_empty()
            || active != fingerprint(round)
        {
            return Err(Error::RoundNotReady);
        }
        self.offsets[round.slots[0] as usize] = round
            .windows
            .first()
            .ok_or(Error::RoundNotReady)?
            .keep(path)
            .map_err(|_| Error::BadPlan)?
            .length;
        self.active = None;
        Ok(())
    }

    /// A slot's state and history to zero (upstream decode_round.zig:226
    /// reset).
    pub fn reset(&mut self, slot: u32) -> Result<(), Error> {
        if self.failed || self.active.is_some() || slot >= self.slots {
            return Err(Error::RoundNotReady);
        }
        let queue = unsafe { (*self.model).queue.clone() };
        let cb = CommandBuffer::from_queue(&queue);
        let pass = OwnedPass::compute(cb.clone());
        let e = pass.encoder();
        self.gdn.clear_slot(slot, &e).map_err(|_| Error::BadPlan)?;
        pass.end();
        cb.commit();
        cb.wait();
        if cb.failure().is_some() {
            self.failed = true;
            return Err(Error::RoundGpuFailure);
        }
        self.offsets[slot as usize] = 0;
        Ok(())
    }

    fn params(&self, rows: usize) -> Result<abi::Params, Error> {
        self.gdn
            .budget
            .shape
            .params(
                rows,
                self.slots as usize,
                abi::WeightKinds {
                    conv: abi::Storage::Bf16,
                    a_log: abi::Storage::Bf16,
                    dt: abi::Storage::Bf16,
                    norm: abi::Storage::Bf16,
                },
            )
            .map_err(|_| Error::BadPlan)
    }

    fn metadata(&self) -> Metadata {
        let frame = unsafe { &(*self.model).frame };
        Metadata {
            parents: frame.get(Field::Parents),
            windows: frame.get(Field::Windows),
            row_slots: frame.get(Field::RowSlots),
            segments: frame.get(Field::Segments),
            keeps: frame.get(Field::Keeps),
            kept_rows: frame.get(Field::KeptRows),
        }
    }

    fn attention_plan(&self, round: &Round) -> Result<attn::Plan, Error> {
        let m = unsafe { &*self.model };
        if round.windows.len() > 8 {
            return Err(Error::AttentionStreams);
        }
        let mut windows: Vec<attn_plan::Window<'_>> = Vec::with_capacity(round.windows.len());
        for window in &round.windows {
            windows.push(attn_plan::Window {
                parents: &window.parents,
                start: window.start,
                capacity: self.capacity,
            });
        }
        attn::Plan::init(
            &windows,
            attn_plan::Geometry {
                shared_prefix: m.device.tensor_units(),
                ..attn_plan::Geometry::default()
            },
        )
        .map_err(|_| Error::BadPlan)
    }

    // the session's field accessors (upstream reaches into the runner's
    // fields directly)
    pub fn frame_capacity(&self) -> u32 {
        unsafe { (*self.model).frame.capacity }
    }

    pub fn offset(&self, slot: usize) -> u32 {
        self.offsets[slot]
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    pub fn vocab(&self) -> u32 {
        unsafe { (*self.model).config.vocab as u32 }
    }

    pub fn conv_kernel(&self) -> usize {
        unsafe { (*self.model).config.conv_kernel }
    }

    pub fn set_prompt(&mut self, prompt: bool) {
        unsafe { (*self.model).kernels.prompt = prompt }
    }

    pub fn state(&self) -> (bool, bool, u32) {
        (self.failed, self.active.is_some(), self.offsets[0])
    }

    pub fn state4(&self) -> (bool, bool, u32, usize) {
        (
            self.failed,
            self.active.is_some(),
            self.offsets[0],
            self.slots as usize,
        )
    }

    pub fn gdn_layers(&self) -> usize {
        self.gdn.budget.layers
    }

    pub fn committed(
        &self,
        layer: usize,
        slot: usize,
        recurrent: bool,
    ) -> Result<&[u8], crate::gdn_pool_gpu::Error> {
        self.gdn.committed(layer, slot, recurrent)
    }

    pub fn kv_heads(&self) -> usize {
        unsafe { (*self.model).config.kv_heads }
    }

    pub fn cache_layers(&self, slots: usize) -> usize {
        self.caches.len() / slots
    }

    /// One slot's K/V rows across the attention layers at this runner's
    /// capacity (`kv_slots.zig:107 slotBytes`).
    #[must_use]
    pub fn slot_bytes(&self) -> u64 {
        let m = unsafe { &*self.model };
        self.cache_layers(self.slots as usize) as u64
            * 2
            * u64::from(self.capacity)
            * m.config.kv_dim() as u64
            * 2
    }

    /// The rollback bank bytes the GDN pool has not leased yet
    /// (`gdn_pool_gpu.zig:174 missingBeforeBytes`): this host runner keeps no
    /// leased bank, so the full per-slot state slab is still later memory.
    #[must_use]
    pub fn missing_before_bytes(&self) -> u64 {
        self.gdn.budget.state as u64
    }

    pub fn cache_ref(
        &self,
        index: usize,
    ) -> (
        &tensorfold_metal::Buffer,
        usize,
        &tensorfold_metal::Buffer,
        usize,
        u32,
        u32,
        u32,
    ) {
        let cache = &self.caches[index];
        (
            &cache.keys.buffer,
            cache.keys.offset,
            &cache.values.buffer,
            cache.values.offset,
            cache.capacity,
            cache.key_stride,
            cache.value_stride,
        )
    }

    pub fn logits(&self) -> (usize, &tensorfold_metal::Buffer) {
        unsafe {
            let m: &Model = &*self.model;
            // the ref's buffer is a clone of the frame's own handle; index
            // back into the frame so the slice borrows self
            let index = Field::Logits as usize;
            (m.config.vocab, &m.frame.buffers[index])
        }
    }

    pub fn capture_taps(&mut self, capture: bool) {
        self.capture_taps = capture;
    }

    /// The capture flag's read (the draft half's save/restore).
    pub fn capture_taps_state(&self) -> bool {
        self.capture_taps
    }

    /// The tap layers' read (the draft half's save/restore).
    pub fn taps_ids(&self) -> [usize; 5] {
        self.taps.ids_read()
    }

    /// The model's pointer (the generation's binding check).
    pub fn model_ptr(&self) -> *mut Model {
        self.model
    }

    pub fn hidden(&self) -> usize {
        unsafe { (*self.model).config.hidden }
    }

    pub fn target_layers(&self) -> u32 {
        unsafe { (*self.model).config.layers as u32 }
    }

    pub fn device(&self) -> tensorfold_metal::Device {
        unsafe { (*self.model).device.clone() }
    }

    pub fn queue_handle(&self) -> tensorfold_metal::Queue {
        unsafe { (*self.model).queue.clone() }
    }

    pub fn glue(&self) -> &'static crate::glue_gpu::Kernels {
        // Safety: the model owns the glue for the process's engine life
        // (the port's leaked-engine contract).
        unsafe {
            let glue: &crate::glue_gpu::Kernels = &(*self.model).glue;
            std::mem::transmute::<&crate::glue_gpu::Kernels, &'static crate::glue_gpu::Kernels>(
                glue,
            )
        }
    }

    /// The taps' gather over the accepted path (upstream's
    /// `r.taps.accepted(...)`).
    pub fn taps_accepted(
        &self,
        glue: &crate::glue_gpu::Kernels,
        e: &Encoder<'_>,
        path: &[u32],
        kept: &Buffer,
        out: &Buffer,
    ) -> Result<(), crate::taps::Error> {
        self.taps.accepted(
            glue,
            e,
            path,
            &crate::glue_gpu::Ref {
                buffer: kept.clone(),
                offset: 0,
            },
            &crate::glue_gpu::Ref {
                buffer: out.clone(),
                offset: 0,
            },
        )
    }

    pub fn taps_complete(&self) -> Result<(), crate::taps::Error> {
        self.taps.complete()
    }

    pub fn taps_set_ids(&mut self, ids: [usize; 5]) {
        self.taps.set_ids(ids);
    }

    pub fn taps_buffer(&self) -> Buffer {
        self.taps.buffer()
    }

    pub fn taps_width(&self) -> u32 {
        self.taps.width()
    }

    pub fn taps_capacity(&self) -> u32 {
        self.taps.capacity()
    }

    /// The frame's logits view (upstream's `frame.get(.logits)`).
    pub fn logits_ref(&self) -> crate::attention::Ref {
        let m = unsafe { &*self.model };
        let g = m.frame.get(crate::gpu_frame::Field::Logits);
        crate::attention::Ref {
            buffer: g.buffer.clone(),
            offset: g.offset,
        }
    }

    /// The generation's failure latch (upstream's `g.runner.failed = true`).
    pub fn fail(&mut self) {
        self.failed = true;
    }

    /// The pool's state slab's bytes per layer (upstream's
    /// `pool.budget.shape.state * 4`).
    /// The pool's committed span (upstream's `r.gdn.committedSpan`).
    pub fn committed_span(
        &self,
        layer: usize,
        slot: usize,
        recurrent: bool,
    ) -> Result<crate::gdn::Span, crate::gdn_pool_gpu::Error> {
        self.gdn.committed_span(layer, slot, recurrent)
    }

    pub fn gdn_state_bytes(&self) -> usize {
        self.gdn.budget.shape.state * 4
    }

    /// The pool's conv slab's bytes per layer (upstream's
    /// `pool.budget.shape.conv * 2`).
    pub fn gdn_conv_bytes(&self) -> usize {
        self.gdn.budget.shape.conv * 2
    }

    /// The span's buffer (the pool's own handle; the snapshot's parts
    /// borrow it).
    pub fn gdn_buffer<'a>(&'a self, span: &crate::gdn::Span) -> &'a Buffer {
        self.gdn.buffer_of(span)
    }

    /// An offset's write (upstream's direct `r.offsets[0] = st.at`).
    pub fn set_offset(&mut self, slot: usize, value: u32) {
        self.offsets[slot] = value;
    }

    /// The model's context limit (upstream's `model.config.max_position`).
    pub fn max_position_limit(&self) -> u32 {
        unsafe { (*self.model).config.max_position as u32 }
    }

    pub fn eos_list(&self) -> Vec<u32> {
        let m = unsafe { &*self.model };
        m.config.eos.clone()
    }

    fn layer_caches(&self, layer: usize, round: &Round) -> Vec<attn::Cache> {
        let mut out = Vec::with_capacity(round.slots.len());
        layer_caches_into(&self.caches, self.slots, layer, round, &mut out);
        out
    }
}

/// Fill one layer's cache handles without allocating when `out` already has capacity.
#[doc(hidden)]
pub fn layer_caches_into(
    caches: &[attn::Cache],
    slots: u32,
    layer: usize,
    round: &Round,
    out: &mut Vec<attn::Cache>,
) {
    out.clear();
    out.extend(
        round
            .slots
            .iter()
            .map(|slot| caches[layer * slots as usize + *slot as usize].clone()),
    );
}

/// One stream's scratch key/value buffers (upstream decode_round.zig:316
/// allocation).
fn allocation(device: &Device, owned: &mut Vec<Buffer>, bytes: usize) -> Buffer {
    let buffer = device.buffer_with_options(
        bytes,
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
    );
    owned.push(buffer.clone());
    buffer
}

/// The round's fingerprint (upstream decode_round.zig:324  fingerprint).
fn fingerprint(round: &Round) -> [u8; 32] {
    fn bytes<T>(slice: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
        }
    }
    let mut hash = Sha256::new();
    hash.update(bytes(&round.ids));
    hash.update(bytes(&round.slots));
    hash.update(bytes(&round.feed_positions));
    hash.update(bytes(&round.draw_positions));
    hash.update(bytes(&round.firsts));
    for window in &round.windows {
        hash.update(window.start.to_ne_bytes());
        hash.update(window.taps.to_ne_bytes());
        hash.update(bytes(&window.parents));
        hash.update(bytes(&window.conv));
    }
    hash.finalize().into()
}

/// The segments' adapter over the walk's stages (upstream builds the Stages
/// with `.ptr = r` fn-pointer hooks; the adapter owns boxed closures over
/// the runner's raw pointer and moves them into the Stages at begin).
struct StagesAdapter {
    runner: *mut Runner,
    rows: u32,
    head: Head,
    gdn: Option<GdnFn>,
    attention: Option<AttnFn>,
    tap: Option<TapFn>,
    /// built on begin, driven through finish
    stages: Option<forward::Stages>,
}

type GdnFn = Box<dyn FnMut(&Encoder<'_>, usize, &Gdn, &mut Frame, u32) -> HookResult>;
type AttnFn =
    Box<dyn FnMut(&Encoder<'_>, usize, &gpu_weights::Attention, &mut Frame, u32) -> HookResult>;
type TapFn = Box<dyn Fn(&Encoder<'_>, usize, &crate::glue_gpu::Ref, u32) -> HookResult>;

/// The gdn hook (upstream decode_round.zig:297  gdnForward).
fn gdn_fn(runner: *mut Runner) -> GdnFn {
    Box::new(
        move |e: &Encoder<'_>,
              block: usize,
              weights: &Gdn,
              frame: &mut Frame,
              rows: u32|
              -> HookResult {
            let r = unsafe { &mut *runner };
            let plan = unsafe {
                r.current_gdn
                    .as_ref()
                    .ok_or_else(|| -> Box<dyn std::error::Error> {
                        "RoundNotReady".to_string().into()
                    })?
            };
            let model = unsafe { &mut *r.model };
            let mut hook = gdn_hook::Hook {
                pool: &mut r.gdn,
                quant: &mut model.kernels,
                glue: &model.glue,
                plan,
                linear_index: &r.linear_index,
                accepted_chain: r.accepted_chain,
            };
            hook.forward(e, block, weights, frame, rows)
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)
        },
    )
}

/// The attention hook (upstream decode_round.zig:305  attentionForward).
fn attention_fn(runner: *mut Runner) -> AttnFn {
    Box::new(
        move |e: &Encoder<'_>,
              block: usize,
              weights: &gpu_weights::Attention,
              f: &mut Frame,
              rows: u32|
              -> HookResult {
            let r = unsafe { &mut *runner };
            let plan = unsafe {
                r.current_attention
                    .as_ref()
                    .ok_or_else(|| -> Box<dyn std::error::Error> {
                        "RoundNotReady".to_string().into()
                    })?
            };
            let round = unsafe {
                r.current_round
                    .as_ref()
                    .ok_or_else(|| -> Box<dyn std::error::Error> {
                        "RoundNotReady".to_string().into()
                    })?
            };
            let model = unsafe { &mut *r.model };
            let layer = r.attention_index[block] as usize;
            layer_caches_into(&r.caches, r.slots, layer, round, &mut r.cache_scratch);
            r.bindings[layer]
                .upload(plan, &r.cache_scratch)
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
            let sums = forward::sums_fn(f, Field::Sums, rows);
            model
                .kernels
                .quant(
                    e,
                    &weights.q,
                    &f.get(Field::Input),
                    Some(&sums),
                    &f.get(Field::Dims),
                    &f.get(Field::QGate),
                    rows,
                )
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
            let sums = forward::sums_fn(f, Field::Sums, rows);
            model
                .kernels
                .quant(
                    e,
                    &weights.kv,
                    &f.get(Field::Input),
                    Some(&sums),
                    &f.get(Field::Dims),
                    &f.get(Field::Mixed),
                    rows,
                )
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
            e.barrier();
            model
                .glue
                .unstack(
                    e,
                    &f.get(Field::Mixed),
                    &f.get(Field::Key),
                    &crate::glue_gpu::Slice {
                        rows,
                        width: 1024,
                        stride: 2048,
                        offset: 0,
                    },
                )
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
            model
                .glue
                .unstack(
                    e,
                    &f.get(Field::Mixed),
                    &f.get(Field::Value),
                    &crate::glue_gpu::Slice {
                        rows,
                        width: 1024,
                        stride: 2048,
                        offset: 1024,
                    },
                )
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
            e.barrier();
            let to_attn = |g: &crate::glue_gpu::Ref| attn::Ref {
                buffer: g.buffer.clone(),
                offset: g.offset,
            };
            let qg = to_attn(&f.get(Field::QGate));
            let mixed = to_attn(&f.get(Field::Mixed));
            let key = to_attn(&f.get(Field::Key));
            let value = to_attn(&f.get(Field::Value));
            let q_gain = to_attn(&crate::gpu_weights::ref_of(&weights.q_norm));
            let k_gain = to_attn(&crate::gpu_weights::ref_of(&weights.k_norm));
            let norm_q = to_attn(&f.get(Field::NormQuery));
            let norm_k = to_attn(&f.get(Field::NormKey));
            let query = to_attn(&f.get(Field::Query));
            let rotated_key = to_attn(&f.get(Field::RotatedKey));
            let positions = to_attn(&f.get(Field::Positions));
            r.attention
                .preprocess(
                    e,
                    &attn::Preprocess {
                        qg: &qg,
                        mixed: &mixed,
                        q_gain: &q_gain,
                        k_gain: &k_gain,
                        norm_q: &norm_q,
                        norm_k: &norm_k,
                        query: &query,
                        rotated_key: &rotated_key,
                        positions: &positions,
                        rows,
                        eps: model.config.eps,
                        theta: model.config.rope_theta,
                        h_end: 0,
                        w_end: 0,
                        plane: 0,
                        geometry: plan.geometry,
                        key_row_stride: 0,
                        key: Some(&key),
                        value: Some(&value),
                    },
                )
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
            let q = to_attn(&f.get(Field::Query));
            let k = to_attn(&f.get(Field::RotatedKey));
            let v = to_attn(&f.get(Field::Value));
            let out = to_attn(&f.get(Field::MixerOut));
            let gate = to_attn(&f.get(Field::QGate));
            r.attention
                .encode(
                    e,
                    &r.scratch,
                    &r.bindings[layer],
                    plan,
                    &q,
                    &k,
                    &v,
                    &out,
                    &r.cache_scratch,
                    Some(&gate),
                    model.kernels.prompt,
                )
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
            Ok(())
        },
    )
}

/// The drafter's tap (upstream decode_round.zig:331  tap).
fn tap_fn(runner: *mut Runner) -> TapFn {
    Box::new(
        move |e: &Encoder<'_>,
              layer: usize,
              hidden: &crate::glue_gpu::Ref,
              rows: u32|
              -> HookResult {
            let r = unsafe { &mut *runner };
            let model = unsafe { &*r.model };
            r.taps
                .record(&model.glue, e, layer, hidden, rows)
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)
        },
    )
}

impl SegmentsHooks for StagesAdapter {
    fn begin(&mut self, lane: &mut Lane) -> Result<(), String> {
        if lane.k != 0 {
            return Err("BadFrameRows".to_string());
        }
        let hooks = forward::Mixer {
            gdn: self.gdn.take().ok_or("hooks driven twice")?,
            attention: self.attention.take().ok_or("hooks driven twice")?,
            tap: self.tap.take(),
        };
        let model = unsafe { (*self.runner).model };
        self.stages = Some(forward::Stages {
            model,
            rows: self.rows,
            hooks,
            pending: None,
            hidden: None,
            residual: None,
            head: self.head,
        });
        self.stages
            .as_mut()
            .unwrap()
            .begin(&lane.encoder())
            .map_err(|err| err.to_string())
    }

    fn wait(&self, _i: usize) -> SegWait {
        SegWait::Mixer
    }

    fn handoff(&mut self, _lane: &mut Lane, _i: usize) -> Result<(), String> {
        Ok(())
    }

    fn pre(&mut self, lane: &mut Lane, i: usize) -> Result<(), String> {
        self.stages
            .as_mut()
            .unwrap()
            .pre(&lane.encoder(), i)
            .map_err(|err| err.to_string())
    }

    fn mixer(&mut self, lane: &mut Lane, i: usize) -> Result<(), String> {
        self.stages
            .as_mut()
            .unwrap()
            .mixer(&lane.encoder(), i)
            .map_err(|err| err.to_string())
    }

    fn post(&mut self, lane: &mut Lane, i: usize) -> Result<(), String> {
        self.stages
            .as_mut()
            .unwrap()
            .post(&lane.encoder(), i)
            .map_err(|err| err.to_string())
    }

    fn finish(&mut self, lane: &mut Lane) -> Result<(), String> {
        self.stages
            .as_mut()
            .unwrap()
            .finish(&lane.encoder())
            .map_err(|err| err.to_string())
    }
}

#[cfg(test)]
mod cache_scratch_tests {
    use super::*;

    #[test]
    fn layer_caches_reuses_output_capacity() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let buffer = gpu
            .device()
            .buffer_with_options(16, MTLResourceOptions::StorageModeShared);
        let cache = attn::Cache {
            keys: attn::Ref {
                buffer: buffer.clone(),
                offset: 0,
            },
            values: attn::Ref { buffer, offset: 0 },
            capacity: 1,
            key_stride: 0,
            value_stride: 0,
            pages: None,
        };
        let caches = vec![cache];
        let round = Round {
            ids: Vec::new(),
            feed_positions: Vec::new(),
            draw_positions: Vec::new(),
            windows: Vec::new(),
            slots: vec![0],
            firsts: Vec::new(),
        };
        let mut out = Vec::with_capacity(1);
        layer_caches_into(&caches, 1, 0, &round, &mut out);
        let pointer = out.as_ptr();
        layer_caches_into(&caches, 1, 0, &round, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out.capacity(), 1);
        assert_eq!(pointer, out.as_ptr());
    }
}
