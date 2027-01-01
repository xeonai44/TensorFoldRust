//! One compute pipeline over set-0 storage buffers and push constants:
//! checked SPIR-V, limits, bindings and dispatch.
//!
//! Port of `zig/src/vulkan/dispatch.zig` (537 lines), including the four
//! host tests. GPU pipeline/pool creation (`Pipeline::init`/`deinit`) is a
//! hardware-only walk and is not ported; the checked host side
//! (`local_size`, limit checks, binding/hazard checks and fence-tied
//! descriptor-set leasing) is complete.

use crate::commands::{self, Commands};
use crate::device::{Device, Limits};
use crate::hazard::Range;
use crate::memory::Kind;
use crate::runtime::Error as RuntimeError;
use crate::vk::{self, DescriptorBufferInfo, Handle};
use core::ffi::c_void;

/// Every refusal of the dispatch host side; upstream's `dispatch.Error` is
/// `runtime.Error || error{...}`.
///
/// Upstream: `dispatch.zig:11  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DriverUnavailable,
    MissingSymbol,
    VulkanVersion,
    VulkanFailed,
    OutOfMemory,
    Timeout,
    InFlight,
    FencePoisoned,
    CommandBufferInvalid,
    DeviceLost,
    NoDevice,
    SoftwareDevice,
    NoComputeQueue,
    MissingFeature,
    OutOfRange,
    Misaligned,
    TooLarge,
    NotMapped,
    Invalid,
    BadSpirv,
    NoLocalSize,
    TooManyBindings,
    BadPushSize,
    BadWorkgroup,
    BadGroupCount,
    BadBindings,
    Aliased,
    DescriptorSetsBusy,
    /// `attention.zig`'s ContextTooLong: the visible key prefix passes the model's cap.
    ContextTooLong,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

impl From<RuntimeError> for Error {
    fn from(e: RuntimeError) -> Error {
        match e {
            RuntimeError::DriverUnavailable => Error::DriverUnavailable,
            RuntimeError::MissingSymbol => Error::MissingSymbol,
            RuntimeError::VulkanVersion => Error::VulkanVersion,
            RuntimeError::VulkanFailed => Error::VulkanFailed,
            RuntimeError::OutOfMemory => Error::OutOfMemory,
            RuntimeError::Timeout => Error::Timeout,
            RuntimeError::InFlight => Error::InFlight,
            RuntimeError::FencePoisoned => Error::FencePoisoned,
            RuntimeError::CommandBufferInvalid => Error::CommandBufferInvalid,
            RuntimeError::DeviceLost => Error::DeviceLost,
            RuntimeError::NoDevice => Error::NoDevice,
            RuntimeError::SoftwareDevice => Error::SoftwareDevice,
            RuntimeError::NoComputeQueue => Error::NoComputeQueue,
            RuntimeError::MissingFeature => Error::MissingFeature,
            RuntimeError::OutOfRange => Error::OutOfRange,
            RuntimeError::Misaligned => Error::Misaligned,
            RuntimeError::TooLarge => Error::TooLarge,
            RuntimeError::NotMapped => Error::NotMapped,
            RuntimeError::Invalid => Error::Invalid,
        }
    }
}

/// The most bindings a pipeline may declare.
///
/// Upstream: `dispatch.zig:14  pub const max_bindings`.
pub const MAX_BINDINGS: usize = 10;

/// Dispatches recorded into one submission, so a descriptor set per
/// dispatch; run submits at half of it.
///
/// Upstream: `dispatch.zig:17  pub const batch_max`.
pub const BATCH_MAX: u32 = 1024;
const BATCH_FLUSH: u32 = BATCH_MAX / 2;

#[derive(Clone, Copy, Debug, Default)]
struct Lease {
    stream: u64,
    epoch: u64,
}

/// The shader's set 0: storage buffers 0..bindings-1, its push bytes, and a
/// mask of the bindings it writes.
///
/// Upstream: `dispatch.zig:23  pub const Layout`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub bindings: u32,
    pub push_bytes: u32,
    pub writes: u32,
}

/// A device-local byte range for one binding.
///
/// Upstream: `dispatch.zig:26  pub const Binding`.
#[derive(Clone, Copy)]
pub struct Binding {
    pub buffer: *const crate::memory::Buffer,
    pub offset: u64,
    pub len: u64,
}

/// The split of a pipeline's bound ranges into reads and writes.
pub struct Split<'a> {
    pub reads: &'a [Range],
    pub writes: &'a [Range],
}

/// One compute pipeline.
///
/// Upstream: `dispatch.zig:28  pub const Pipeline`.
pub struct Pipeline {
    pub dev: *const Device,
    pub layout: Layout,
    /// The entry point's workgroup size, read from the module itself (localSize).
    pub local: [u32; 3],
    pub set_layout: Handle,
    pub pipeline_layout: Handle,
    pub pipeline: Handle,
    pub pool: Handle,
    /// Pool of descriptor sets leased per dispatch and released only when the
    /// owning stream fences or discards.
    pub sets: [Handle; BATCH_MAX as usize],
    leases: [Lease; BATCH_MAX as usize],
    pub next_slot: usize,
    pub bound: bool,
    staged: [DescriptorBufferInfo; MAX_BINDINGS],
    /// The byte range of each binding of the current bind, for the hazard
    /// check of the next run.
    pub ranges: [Range; MAX_BINDINGS],
}

impl Pipeline {
    /// A test/host pipeline with no GPU objects created; `sets` holds the
    /// descriptor-set handles the caller provides.
    ///
    /// Upstream's tests construct `Pipeline` as a Zig struct literal with
    /// undefined handles and `@splat(null)` sets.
    pub fn host_stub(dev: *const Device, layout: Layout, local: [u32; 3], sets: [Handle; BATCH_MAX as usize]) -> Pipeline {
        Pipeline {
            dev,
            layout,
            local,
            set_layout: std::ptr::null_mut(),
            pipeline_layout: std::ptr::null_mut(),
            pipeline: std::ptr::null_mut(),
            pool: std::ptr::null_mut(),
            sets,
            leases: [Lease::default(); BATCH_MAX as usize],
            next_slot: 0,
            bound: false,
            staged: [DescriptorBufferInfo::default(); MAX_BINDINGS],
            ranges: [Range::default(); MAX_BINDINGS],
        }
    }

    /// Destroys the GPU objects; call only after the last submission that used
    /// this pipeline returned success.
    ///
    /// Upstream: `dispatch.zig:154  pub fn deinit`.
    pub fn deinit(&mut self) {
        // SAFETY: the device pointer is live for the pipeline's life.
        let dev = unsafe { &*self.dev };
        if let Some(f) = dev.api.vk_destroy_descriptor_pool {
            // SAFETY: the pool was created for this pipeline and is destroyed once.
            unsafe { f(dev.handle, self.pool, std::ptr::null()) };
        }
        if let Some(f) = dev.api.vk_destroy_pipeline {
            // SAFETY: the pipeline belongs to this device and is destroyed once.
            unsafe { f(dev.handle, self.pipeline, std::ptr::null()) };
        }
        if let Some(f) = dev.api.vk_destroy_pipeline_layout {
            // SAFETY: the layout belongs to this device and is destroyed once.
            unsafe { f(dev.handle, self.pipeline_layout, std::ptr::null()) };
        }
        if let Some(f) = dev.api.vk_destroy_descriptor_set_layout {
            // SAFETY: the set layout belongs to this device and is destroyed once.
            unsafe { f(dev.handle, self.set_layout, std::ptr::null()) };
        }
    }

    /// Validates and stages device-local bindings; actual descriptor sets are
    /// written only at fence-checked checkout.
    ///
    /// Upstream: `dispatch.zig:167  pub fn bind`.
    pub fn bind(&mut self, bindings: &[Binding]) -> Result<(), Error> {
        if bindings.len() != self.layout.bindings as usize {
            return Err(Error::BadBindings);
        }
        let mut infos = [DescriptorBufferInfo::default(); MAX_BINDINGS];
        for (i, b) in bindings.iter().enumerate() {
            // SAFETY: the caller passes live buffers for the duration of the bind.
            let buf = unsafe { &*b.buffer };
            // SAFETY: the device pointer is live for the pipeline's life.
            let dev = unsafe { &*self.dev };
            if buf.kind != Kind::Device || !std::ptr::eq(buf.dev, dev) {
                return Err(Error::BadBindings);
            }
            if b.len % 4 != 0 {
                return Err(Error::Misaligned); // 32-bit element arrays: a ragged range drops its last element
            }
            infos[i] = buf.descriptor(b.offset, b.len)?;
        }
        disjoint(bindings, self.layout.writes)?;
        for (i, b) in bindings.iter().enumerate() {
            self.staged[i] = infos[i];
            self.ranges[i] = Range {
                buffer: unsafe { &*b.buffer }.handle.addr(),
                start: b.offset,
                end: b.offset + b.len,
            };
        }
        self.bound = true;
        Ok(())
    }

    fn find_free_slot(&self) -> Option<usize> {
        for off in 0..BATCH_MAX as usize {
            let idx = (self.next_slot + off) % BATCH_MAX as usize;
            let l = self.leases[idx];
            if commands::is_lease_free(l.stream, l.epoch) {
                return Some(idx);
            }
        }
        None
    }

    fn checkout_set(
        &mut self,
        cmds: &mut Commands,
        timeout_ns: Option<u64>,
    ) -> Result<(Handle, usize), Error> {
        let sid = cmds.stream_id()?;
        let mut slot = self.find_free_slot();
        if slot.is_none()
            && let Some(t) = timeout_ns
            && cmds.recording
        {
            let owns_any = self.leases.iter().any(|l| l.stream == sid);
            if owns_any {
                cmds.submit(t)?;
                slot = self.find_free_slot();
            }
        }
        let idx = slot.ok_or(Error::DescriptorSetsBusy)?;
        let mut infos = [DescriptorBufferInfo::default(); MAX_BINDINGS];
        infos[..self.layout.bindings as usize]
            .copy_from_slice(&self.staged[..self.layout.bindings as usize]);
        let mut writes = [vk::VkWriteDescriptorSet {
            s_type: 35,
            p_next: std::ptr::null(),
            dst_set: std::ptr::null_mut(),
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 0,
            descriptor_type: 0,
            p_image_info: std::ptr::null(),
            p_buffer_info: std::ptr::null(),
            p_texel_buffer_view: std::ptr::null(),
        }; MAX_BINDINGS];
        for (i, w) in writes.iter_mut().enumerate().take(self.layout.bindings as usize) {
            *w = vk::VkWriteDescriptorSet {
                s_type: 35,
                p_next: std::ptr::null(),
                dst_set: self.sets[idx],
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: std::ptr::null(),
                p_buffer_info: &infos[i],
                p_texel_buffer_view: std::ptr::null(),
            };
        }
        // SAFETY: the device pointer is live and the writes point at `infos`,
        // which lives through the call.
        let dev = unsafe { &*self.dev };
        if let Some(f) = dev.api.vk_update_descriptor_sets {
            // SAFETY: the count matches the initialized prefix of `writes`.
            unsafe { f(dev.handle, self.layout.bindings, writes.as_ptr(), 0, std::ptr::null()) };
        }
        self.leases[idx] = Lease {
            stream: sid,
            epoch: cmds.epoch,
        };
        self.next_slot = (idx + 1) % BATCH_MAX as usize;
        Ok((self.sets[idx], idx))
    }

    fn validate_dispatch(&self, push: &[u8], groups: [u32; 3]) -> Result<(), Error> {
        if !self.bound {
            return Err(Error::BadBindings);
        }
        if push.len() != self.layout.push_bytes as usize {
            return Err(Error::BadPushSize);
        }
        // SAFETY: the device pointer is live for the pipeline's life.
        let dev = unsafe { &*self.dev };
        let most = dev.properties.limits.max_compute_work_group_count;
        counts(most, groups).inspect_err(|_| {
            if !cfg!(test) {
                eprintln!("vulkan: dispatch {groups:?} groups refused, device allows {most:?}");
            }
        })
    }

    /// Records one dispatch and a barrier after it into an already-open
    /// command buffer on `cmds`.
    ///
    /// Upstream: `dispatch.zig:238  pub fn record`.
    pub fn record(
        &mut self,
        cmds: &mut Commands,
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<(), Error> {
        self.validate_dispatch(push, groups)?;
        if let Some(err) = cmds.poison {
            return Err(err.into());
        }
        if !cmds.recording {
            return Err(Error::CommandBufferInvalid);
        }
        let (set, _) = self.checkout_set(cmds, None)?;
        self.dispatch_set(cmds.cmd, set, push, groups);
        // SAFETY: the device pointer is live and the command buffer is open.
        let dev = unsafe { &*self.dev };
        commands::dispatch_barrier(dev, cmds.cmd);
        Ok(())
    }

    fn dispatch_set(&self, cmd: Handle, set: Handle, push: &[u8], groups: [u32; 3]) {
        // SAFETY: the device pointer is live for the pipeline's life.
        let dev = unsafe { &*self.dev };
        let api = dev.api;
        if let Some(f) = api.vk_cmd_bind_pipeline {
            // SAFETY: the pipeline handle and command buffer belong to this device.
            unsafe { f(cmd, vk::VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline) };
        }
        if let Some(f) = api.vk_cmd_bind_descriptor_sets {
            // SAFETY: the descriptor set handle belongs to this pipeline's pool.
            unsafe {
                f(
                    cmd,
                    vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.pipeline_layout,
                    0,
                    1,
                    &set,
                    0,
                    std::ptr::null(),
                )
            };
        }
        if !push.is_empty()
            && let Some(f) = api.vk_cmd_push_constants
        {
            // SAFETY: the push slice is the layout's exact byte length.
            unsafe {
                f(
                    cmd,
                    self.pipeline_layout,
                    vk::VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    self.layout.push_bytes,
                    push.as_ptr() as *const c_void,
                )
            };
        }
        if let Some(f) = api.vk_cmd_dispatch {
            // SAFETY: the group counts were validated against device limits.
            unsafe { f(cmd, groups[0], groups[1], groups[2]) };
        }
    }

    /// Splits bound ranges into reads and writes; an unbound pipeline's ranges
    /// are undefined, so refuse first.
    ///
    /// Upstream: `dispatch.zig:255  fn hazardSplit`.
    pub fn hazard_split<'a>(
        &self,
        reads: &'a mut [Range; MAX_BINDINGS],
        writes: &'a mut [Range; MAX_BINDINGS],
    ) -> Result<Split<'a>, Error> {
        if !self.bound {
            return Err(Error::BadBindings);
        }
        let mut n_reads = 0usize;
        let mut n_writes = 0usize;
        for (i, r) in self.ranges[..self.layout.bindings as usize]
            .iter()
            .enumerate()
        {
            if (self.layout.writes >> i) & 1 != 0 {
                writes[n_writes] = *r;
                n_writes += 1;
            } else {
                reads[n_reads] = *r;
                n_reads += 1;
            }
        }
        Ok(Split {
            reads: &reads[..n_reads],
            writes: &writes[..n_writes],
        })
    }

    /// Records one dispatch, after a barrier only on a conflict; submits at
    /// half a batch or on descriptor exhaustion.
    ///
    /// Upstream: `dispatch.zig:273  pub fn run`.
    pub fn run(
        &mut self,
        cmds: &mut Commands,
        push: &[u8],
        groups: [u32; 3],
        timeout_ns: u64,
    ) -> Result<(), Error> {
        self.validate_dispatch(push, groups)?;
        let mut reads = [Range::default(); MAX_BINDINGS];
        let mut writes = [Range::default(); MAX_BINDINGS];
        let (n_reads, n_writes) = {
            let split = self.hazard_split(&mut reads, &mut writes)?;
            (split.reads.len(), split.writes.len())
        };
        let (set, slot) = self.checkout_set(cmds, Some(timeout_ns))?;
        let cmd = match cmds.begin() {
            Ok(c) => c,
            Err(e) => {
                self.leases[slot] = Lease::default();
                return Err(e.into());
            }
        };
        if cmds
            .hazards
            .conflicts(&reads[..n_reads], &writes[..n_writes])
        {
            // SAFETY: the device pointer is live and the command buffer is open.
            let dev = unsafe { &*self.dev };
            commands::dispatch_barrier(dev, cmd);
            cmds.hazards.clear();
        }
        self.dispatch_set(cmd, set, push, groups);
        cmds.hazards.add(&reads[..n_reads], &writes[..n_writes]);
        cmds.pending += 1;
        if cmds.pending >= BATCH_FLUSH {
            cmds.submit(timeout_ns)?;
        }
        Ok(())
    }
}

const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_SPEC_CONSTANT: u16 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u16 = 51;
const OP_DECORATE: u16 = 71;
const OP_EXECUTION_MODE_ID: u16 = 331;

/// Validates SPIR-V and reads main's workgroup size; refuses LocalSizeId
/// because maintenance4 is not enabled.
///
/// Upstream: `dispatch.zig:318  pub fn localSize`.
pub fn local_size(code: &[u8]) -> Result<[u32; 3], Error> {
    if code.len() < 20 || code.len() % 4 != 0 {
        return Err(Error::BadSpirv);
    }
    let w: Vec<u32> = code
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let minor = (w[1] >> 8) & 0xff;
    if w[0] != 0x0723_0203 || w[1] >> 16 != 1 || minor > 6 || w[3] == 0 || w[4] != 0 {
        return Err(Error::BadSpirv);
    }
    let mut entry: Option<u32> = None;
    let mut literal: Option<[u32; 3]> = None;
    let mut by_id = false;
    let mut builtin: Option<u32> = None;
    let mut composite: Option<[u32; 3]> = None;
    let mut i: usize = 5;
    while i < w.len() {
        let in_ = instruction(&w, i)?;
        let code_op = (in_[0] & 0xffff) as u16;
        let ours = in_.len() == 6 && entry.is_some() && in_[1] == entry.expect("entry");
        match code_op {
            OP_ENTRY_POINT => {
                if in_.len() >= 5
                    && in_[1] == 5
                    && in_[3].to_le_bytes() == *b"main"
                    && (in_[4] & 0xff) == 0
                {
                    entry = Some(in_[2]);
                }
            }
            OP_EXECUTION_MODE => {
                if ours && in_[2] == 17 {
                    literal = Some([in_[3], in_[4], in_[5]]);
                }
            }
            OP_EXECUTION_MODE_ID => {
                if ours && in_[2] == 38 {
                    by_id = true;
                }
            }
            OP_DECORATE => {
                if in_.len() == 4 && in_[2] == 11 && in_[3] == 25 {
                    builtin = Some(in_[1]);
                }
            }
            OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE
                if in_.len() == 6
                    && builtin.is_some()
                    && in_[2] == builtin.expect("builtin") =>
            {
                composite = Some([in_[3], in_[4], in_[5]]);
            }
            _ => {}
        }
        i += (w[i] >> 16) as usize;
    }
    if entry.is_none() {
        return Err(Error::NoLocalSize);
    }
    if by_id {
        return Err(Error::MissingFeature);
    }
    if builtin.is_none() {
        return literal.ok_or(Error::NoLocalSize);
    }
    let ids = composite.ok_or(Error::NoLocalSize)?;
    let mut size: [Option<u32>; 3] = [None, None, None];
    i = 5;
    while i < w.len() {
        let in_ = instruction(&w, i)?;
        let op = (in_[0] & 0xffff) as u16;
        let scalar = in_.len() == 4 && (op == OP_CONSTANT || op == OP_SPEC_CONSTANT);
        if scalar {
            for (id, s) in ids.iter().zip(size.iter_mut()) {
                if in_[2] == *id {
                    *s = Some(in_[3]);
                }
            }
        }
        i += (w[i] >> 16) as usize;
    }
    let mut out = [0u32; 3];
    for (s, o) in size.iter().zip(out.iter_mut()) {
        *o = s.ok_or(Error::NoLocalSize)?;
    }
    Ok(out)
}

fn instruction(w: &[u32], i: usize) -> Result<&[u32], Error> {
    let n = (w[i] >> 16) as usize;
    if n == 0 || n > w.len() - i {
        return Err(Error::BadSpirv);
    }
    Ok(&w[i..i + n])
}

/// Device limits vs a pipeline layout and its local workgroup size.
///
/// Upstream: `dispatch.zig:405  fn fits`.
pub fn fits(limits: &Limits, layout: Layout, local: [u32; 3]) -> Result<(), Error> {
    let buffers = limits
        .max_per_stage_descriptor_storage_buffers
        .min(limits.max_descriptor_set_storage_buffers)
        .min(limits.max_per_stage_resources);
    if layout.bindings == 0
        || layout.bindings > MAX_BINDINGS as u32
        || layout.bindings > buffers
    {
        return Err(Error::TooManyBindings);
    }
    if layout.writes >> layout.bindings != 0 {
        return Err(Error::BadBindings);
    }
    if layout.push_bytes % 4 != 0 || layout.push_bytes > limits.max_push_constants_size {
        return Err(Error::BadPushSize);
    }
    let mut threads: u64 = 1;
    for (n, most) in local.iter().zip(limits.max_compute_work_group_size) {
        if *n == 0 || *n > most {
            return Err(Error::BadWorkgroup);
        }
        threads *= u64::from(*n);
        if threads > u64::from(limits.max_compute_work_group_invocations) {
            return Err(Error::BadWorkgroup);
        }
    }
    Ok(())
}

/// Device workgroup-count limits vs a dispatch grid.
///
/// Upstream: `dispatch.zig:421  fn counts`.
pub fn counts(most: [u32; 3], groups: [u32; 3]) -> Result<(), Error> {
    for (g, m) in groups.iter().zip(most) {
        if *g == 0 || *g > m {
            return Err(Error::BadGroupCount);
        }
    }
    Ok(())
}

/// A written range may not overlap any other binding's range in the same
/// buffer.
///
/// Upstream: `dispatch.zig:427  fn disjoint`.
pub fn disjoint(bindings: &[Binding], writes: u32) -> Result<(), Error> {
    for (i, o) in bindings.iter().enumerate() {
        if (writes >> i) & 1 == 0 {
            continue;
        }
        // SAFETY: the bindings' buffers are live for the bind call.
        let o_buf = unsafe { &*o.buffer };
        for (j, b) in bindings.iter().enumerate() {
            if i == j {
                continue;
            }
            // SAFETY: the bindings' buffers are live for the bind call.
            let b_buf = unsafe { &*b.buffer };
            if o_buf.handle == b_buf.handle
                && o.offset < b.offset + b.len
                && b.offset < o.offset + o.len
            {
                return Err(Error::Aliased);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::field_reassign_with_default)]
    use super::*;
    use crate::device::{Device, DeviceApi, Limits};
    use crate::memory::{Buffer, Kind};
    use std::ptr::without_provenance_mut;
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

    const HEADER: [u32; 5] = [0x0723_0203, 0x0001_0600, 0, 30, 0];
    const MAIN_ENTRY: [u32; 5] = [(5 << 16) | 15, 5, 7, 0x6e69_616d, 0];
    const LOCAL_256: [u32; 6] = [(6 << 16) | 16, 7, 17, 256, 1, 1];
    const CONSTANTS: [u32; 8] = [
        (4 << 16) | 43,
        2,
        10,
        128,
        (4 << 16) | 43,
        2,
        11,
        1,
    ];

    fn bytes(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn entry_words() -> Vec<u32> {
        let mut v = Vec::new();
        v.extend_from_slice(&HEADER);
        v.extend_from_slice(&MAIN_ENTRY);
        v.extend_from_slice(&LOCAL_256);
        v
    }

    /// Mirrors dispatch.zig:371: localSize reads the compute entry's size in
    /// each SPIR-V form and refuses malformed modules.
    #[test]
    fn localsize_reads_the_compute_entrys_size_in_each_spirv_form_and_refuses_malformed_modules() {
        assert_eq!(local_size(&bytes(&entry_words())), Ok([256, 1, 1]));
        let mut by_id = entry_words();
        by_id.extend_from_slice(&[6 << 16 | 331, 7, 38, 10, 11, 11]);
        by_id.extend_from_slice(&CONSTANTS);
        assert_eq!(local_size(&bytes(&by_id)), Err(Error::MissingFeature));
        let mut decorated = entry_words();
        decorated.extend_from_slice(&[(4 << 16) | 71, 20, 11, 25]);
        decorated.extend_from_slice(&CONSTANTS);
        decorated.extend_from_slice(&[(6 << 16) | 44, 3, 20, 10, 11, 11]);
        assert_eq!(local_size(&bytes(&decorated)), Ok([128, 1, 1]));
        assert_eq!(
            local_size(&bytes(&decorated[..decorated.len() - 6])),
            Err(Error::NoLocalSize)
        );
        assert_eq!(local_size(&bytes(&entry_words()[..15])), Err(Error::BadSpirv));
        let mut extra = entry_words();
        extra.push(0);
        assert_eq!(local_size(&bytes(&extra)), Err(Error::BadSpirv));
        let mut bad = entry_words();
        bad[0] = 0x0302_2307;
        assert_eq!(local_size(&bytes(&bad)), Err(Error::BadSpirv));
        bad = entry_words();
        bad[11] = 8; // LocalSize of another function
        assert_eq!(local_size(&bytes(&bad)), Err(Error::NoLocalSize));
        bad = entry_words();
        bad[1] = 0x0001_0700;
        assert_eq!(local_size(&bytes(&bad)), Err(Error::BadSpirv));
    }

    /// Mirrors dispatch.zig:392: device limits refuse bindings, push bytes,
    /// workgroups and group counts past them.
    #[test]
    fn device_limits_refuse_bindings_push_bytes_workgroups_and_group_counts_past_them() {
        let mut l = Limits::default();
        l.max_per_stage_descriptor_storage_buffers = 4;
        l.max_descriptor_set_storage_buffers = 8;
        l.max_per_stage_resources = 8;
        l.max_push_constants_size = 128;
        l.max_compute_work_group_size = [256, 1, 1];
        l.max_compute_work_group_invocations = 256;
        let qmm = Layout {
            bindings: 5,
            push_bytes: 120,
            writes: 1 << 4,
        };
        assert_eq!(fits(&l, qmm, [256, 1, 1]), Err(Error::TooManyBindings));
        l.max_per_stage_descriptor_storage_buffers = 8;
        assert!(fits(&l, qmm, [256, 1, 1]).is_ok());
        assert_eq!(
            fits(
                &l,
                Layout {
                    bindings: 5,
                    push_bytes: 132,
                    writes: 1 << 4
                },
                [256, 1, 1]
            ),
            Err(Error::BadPushSize)
        );
        assert_eq!(
            fits(
                &l,
                Layout {
                    bindings: 5,
                    push_bytes: 120,
                    writes: 1 << 5
                },
                [256, 1, 1]
            ),
            Err(Error::BadBindings)
        );
        assert_eq!(fits(&l, qmm, [512, 1, 1]), Err(Error::BadWorkgroup));
        l.max_compute_work_group_invocations = 128;
        assert_eq!(fits(&l, qmm, [256, 1, 1]), Err(Error::BadWorkgroup));
        // restore the limit the negative case reduced, before the positive cases
        l.max_compute_work_group_invocations = 256;
        assert_eq!(
            counts([65535, 65535, 65535], [0, 1, 1]),
            Err(Error::BadGroupCount)
        );
        assert_eq!(
            counts([65535, 65535, 65535], [65536, 1, 1]),
            Err(Error::BadGroupCount)
        );
        assert!(counts([65535, 65535, 65535], [2, 1, 1]).is_ok());
        // The 10-binding GDN prefill/decode closures fit; 11 do not; fewer
        // offered still refuses (real capacity).
        l.max_per_stage_descriptor_storage_buffers = 10;
        l.max_descriptor_set_storage_buffers = 10;
        l.max_per_stage_resources = 10;
        assert!(
            fits(
                &l,
                Layout {
                    bindings: MAX_BINDINGS as u32,
                    push_bytes: 120,
                    writes: 1 << 9
                },
                [256, 1, 1]
            )
            .is_ok()
        );
        assert_eq!(
            fits(
                &l,
                Layout {
                    bindings: MAX_BINDINGS as u32 + 1,
                    push_bytes: 120,
                    writes: 1 << 10
                },
                [256, 1, 1]
            ),
            Err(Error::TooManyBindings)
        );
        l.max_per_stage_descriptor_storage_buffers = 8;
        assert_eq!(
            fits(
                &l,
                Layout {
                    bindings: MAX_BINDINGS as u32,
                    push_bytes: 120,
                    writes: 1 << 9
                },
                [256, 1, 1]
            ),
            Err(Error::TooManyBindings)
        );
    }

    /// Mirrors dispatch.zig:424: hazardSplit refuses an unbound pipeline
    /// before reading its ranges.
    #[test]
    fn hazardsplit_refuses_an_unbound_pipeline_before_reading_its_ranges() {
        let dev = Device::default();
        let mut p = Pipeline::host_stub(
            &dev,
            Layout {
                bindings: 3,
                push_bytes: 0,
                writes: 0b010,
            },
            [32, 1, 1],
            [std::ptr::null_mut(); BATCH_MAX as usize],
        );
        let mut reads = [Range::default(); MAX_BINDINGS];
        let mut writes = [Range::default(); MAX_BINDINGS];
        assert_eq!(
            p.hazard_split(&mut reads, &mut writes).err(),
            Some(Error::BadBindings)
        );
        p.bound = true;
        p.ranges[0] = Range {
            buffer: 0x10,
            start: 0,
            end: 64,
        };
        p.ranges[1] = Range {
            buffer: 0x20,
            start: 0,
            end: 128,
        };
        p.ranges[2] = Range {
            buffer: 0x30,
            start: 0,
            end: 256,
        };
        let split = p.hazard_split(&mut reads, &mut writes).expect("split");
        assert_eq!(split.reads.len(), 2);
        assert_eq!(split.writes.len(), 1);
        assert_eq!(split.writes[0].buffer, 0x20);
    }

    /// Mirrors dispatch.zig:443: fence-tied descriptor checkout handles >1024
    /// dispatches, interleaved streams and poisoned submits.
    #[test]
    fn fence_tied_descriptor_checkout_handles_1024_dispatches_interleaved_streams_and_poisoned_submits()
    {
        static UPDATES: AtomicUsize = AtomicUsize::new(0);
        static SUBMITS: AtomicUsize = AtomicUsize::new(0);
        static WAIT_RESULT: AtomicI32 = AtomicI32::new(vk::VK_SUCCESS);
        unsafe extern "C" fn ok_reset_cmd(_: Handle, _: u32) -> vk::VkResult {
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn ok_begin(_: Handle, _: *const vk::VkCommandBufferBeginInfo) -> vk::VkResult {
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn ok_end(_: Handle) -> vk::VkResult {
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn ok_submit(
            _: Handle,
            _: u32,
            _: *const vk::VkSubmitInfo,
            _: Handle,
        ) -> vk::VkResult {
            SUBMITS.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn ok_wait(
            _: Handle,
            _: u32,
            _: *const Handle,
            _: u32,
            _: u64,
        ) -> vk::VkResult {
            WAIT_RESULT.load(Ordering::Relaxed)
        }
        unsafe extern "C" fn ok_reset_fence(_: Handle, _: u32, _: *const Handle) -> vk::VkResult {
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn noop_update(
            _: Handle,
            _: u32,
            _: *const vk::VkWriteDescriptorSet,
            _: u32,
            _: *const c_void,
        ) {
            UPDATES.fetch_add(1, Ordering::Relaxed);
        }
        unsafe extern "C" fn noop_bind_pipe(_: Handle, _: u32, _: Handle) {}
        unsafe extern "C" fn noop_bind_desc(
            _: Handle,
            _: u32,
            _: Handle,
            _: u32,
            _: u32,
            _: *const Handle,
            _: u32,
            _: *const u32,
        ) {
        }
        unsafe extern "C" fn noop_dispatch(_: Handle, _: u32, _: u32, _: u32) {}
        unsafe extern "C" fn noop_barrier(
            _: Handle,
            _: u32,
            _: u32,
            _: u32,
            _: u32,
            _: *const vk::VkMemoryBarrier,
            _: u32,
            _: *const c_void,
            _: u32,
            _: *const c_void,
        ) {
        }
        let mut api = DeviceApi::default();
        api.vk_reset_command_buffer = Some(ok_reset_cmd);
        api.vk_begin_command_buffer = Some(ok_begin);
        api.vk_end_command_buffer = Some(ok_end);
        api.vk_queue_submit = Some(ok_submit);
        api.vk_wait_for_fences = Some(ok_wait);
        api.vk_reset_fences = Some(ok_reset_fence);
        api.vk_update_descriptor_sets = Some(noop_update);
        api.vk_cmd_bind_pipeline = Some(noop_bind_pipe);
        api.vk_cmd_bind_descriptor_sets = Some(noop_bind_desc);
        api.vk_cmd_dispatch = Some(noop_dispatch);
        api.vk_cmd_pipeline_barrier = Some(noop_barrier);
        UPDATES.store(0, Ordering::Relaxed);
        SUBMITS.store(0, Ordering::Relaxed);
        WAIT_RESULT.store(vk::VK_SUCCESS, Ordering::Relaxed);
        let mut dev = Device::default();
        dev.handle = without_provenance_mut(0x1000);
        dev.queue = without_provenance_mut(0x2000);
        dev.properties.limits.max_compute_work_group_count = [65535, 65535, 65535];
        dev.properties.limits.min_storage_buffer_offset_alignment = 16;
        dev.properties.limits.max_storage_buffer_range = 1 << 20;
        dev.api = api;
        let mut sets: [Handle; BATCH_MAX as usize] = [std::ptr::null_mut(); BATCH_MAX as usize];
        for (idx, s) in sets.iter_mut().enumerate() {
            *s = without_provenance_mut(0x10000 + idx * 8);
        }
        let mut p = Pipeline::host_stub(
            &dev,
            Layout {
                bindings: 2,
                push_bytes: 0,
                writes: 0b10,
            },
            [64, 1, 1],
            sets,
        );
        let in_buf = Buffer {
            dev: &dev,
            handle: without_provenance_mut(0x10),
            memory: std::ptr::null_mut(),
            len: 256,
            kind: Kind::Device,
            mapped: None,
            coherent: false,
        };
        let out_buf = Buffer {
            dev: &dev,
            handle: without_provenance_mut(0x20),
            memory: std::ptr::null_mut(),
            len: 256,
            kind: Kind::Device,
            mapped: None,
            coherent: false,
        };
        // Multiple binds before dispatch never mutate live descriptor sets.
        let upd0 = UPDATES.load(Ordering::Relaxed);
        let bindings = [
            Binding {
                buffer: &in_buf,
                offset: 0,
                len: 64,
            },
            Binding {
                buffer: &out_buf,
                offset: 0,
                len: 64,
            },
        ];
        assert!(p.bind(&bindings).is_ok());
        assert!(p.bind(&bindings).is_ok());
        assert_eq!(UPDATES.load(Ordering::Relaxed), upd0);
        let make_cmds = |dev: *const Device, cmd: usize, fence: usize| Commands {
            dev,
            pool: std::ptr::null_mut(),
            cmd: without_provenance_mut(cmd),
            fence: without_provenance_mut(fence),
            recording: false,
            pending: 0,
            hazards: crate::hazard::Hazards::default(),
            submitted_before: false,
            poison: None,
            stream_id: 0,
            epoch: 1,
        };
        // >1024 dispatches wrap safely across fenced submits.
        let mut ca = make_cmds(&dev, 0x3000, 0x4000);
        let mut cb = make_cmds(&dev, 0x3100, 0x4100);
        let mut cc = make_cmds(&dev, 0x3200, 0x4200);
        for _ in 0..(BATCH_MAX as usize * 4 + 32) {
            assert!(p.run(&mut ca, &[], [1, 1, 1], 1000).is_ok());
        }
        assert!(ca.submit(1000).is_ok());
        assert!(SUBMITS.load(Ordering::Relaxed) >= 8);
        // Interleaved streams: ca/cb hold batch_flush-1 sets each; cc uses 2
        // and flushes itself without stealing.
        for _ in 0..BATCH_FLUSH - 1 {
            assert!(p.run(&mut ca, &[], [1, 1, 1], 1000).is_ok());
        }
        for _ in 0..BATCH_FLUSH - 1 {
            assert!(p.run(&mut cb, &[], [1, 1, 1], 1000).is_ok());
        }
        assert!(p.run(&mut cc, &[], [1, 1, 1], 1000).is_ok());
        assert!(p.run(&mut cc, &[], [1, 1, 1], 1000).is_ok());
        let sub_before = SUBMITS.load(Ordering::Relaxed);
        assert!(p.run(&mut cc, &[], [1, 1, 1], 1000).is_ok());
        assert_eq!(SUBMITS.load(Ordering::Relaxed), sub_before + 1);
        // When other streams hold all batch_max sets, a stream with no sets
        // of its own gets DescriptorSetsBusy.
        let mut cd = make_cmds(&dev, 0x3300, 0x4300);
        assert!(p.run(&mut cc, &[], [1, 1, 1], 1000).is_ok());
        assert_eq!(
            p.run(&mut cd, &[], [1, 1, 1], 1000).err(),
            Some(Error::DescriptorSetsBusy)
        );
        assert!(ca.submit(1000).is_ok());
        assert!(cb.submit(1000).is_ok());
        assert!(cc.submit(1000).is_ok());
        // A timed-out submit keeps its leased sets locked (not reused while
        // GPU completion is unknown).
        assert!(p.run(&mut cd, &[], [1, 1, 1], 1000).is_ok());
        let leased_sid = cd.stream_id().expect("stream id");
        let leased_ep = cd.epoch;
        WAIT_RESULT.store(vk::VK_TIMEOUT, Ordering::Relaxed);
        assert_eq!(cd.submit(1000), Err(RuntimeError::Timeout));
        assert!(!commands::is_lease_free(leased_sid, leased_ep));
        WAIT_RESULT.store(vk::VK_SUCCESS, Ordering::Relaxed);
        ca.discard();
        cb.discard();
        cc.discard();
        cd.discard();
    }
}
