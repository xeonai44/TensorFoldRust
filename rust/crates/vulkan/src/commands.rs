//! One command buffer and fence on the device's queue, and staged uploads
//! and readbacks through it.
//!
//! Port of `zig/src/vulkan/commands.zig` (594 lines), including the 8 inline
//! tests. `commands_test.zig`'s five tests live in `commands_test.rs`.

use crate::device::Device;
use crate::hazard::{Hazards, Range};
use crate::memory::{self, Buffer, Kind};
use crate::runtime::{self, Error};
use crate::vk::{self, Handle, VkResult};
use core::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_STREAMS: usize = 64;

struct StreamSlot {
    id: AtomicU64,
    completed: AtomicU64,
}

impl StreamSlot {
    const fn new() -> StreamSlot {
        StreamSlot {
            id: AtomicU64::new(0),
            completed: AtomicU64::new(0),
        }
    }
}

static STREAM_GEN: AtomicU64 = AtomicU64::new(1);
static STREAM_SLOTS: [StreamSlot; MAX_STREAMS] = [const { StreamSlot::new() }; MAX_STREAMS];

fn claim_stream_slot() -> Result<u64, Error> {
    for (idx, slot) in STREAM_SLOTS.iter().enumerate() {
        let generation = STREAM_GEN.fetch_add(1, Ordering::Relaxed);
        let id = (generation << 8) | idx as u64;
        if slot
            .id
            .compare_exchange(0, id, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            slot.completed.store(0, Ordering::Release);
            return Ok(id);
        }
    }
    Err(Error::OutOfMemory)
}

/// True when `stream_id` has completed `epoch` (fence signalled or discarded)
/// or was cleanly deinitialized.
///
/// Upstream: `commands.zig:26  pub fn isLeaseFree`.
pub fn is_lease_free(stream_id: u64, epoch: u64) -> bool {
    if stream_id == 0 {
        return true;
    }
    let idx = (stream_id & 0xff) as usize;
    if idx >= MAX_STREAMS {
        return true;
    }
    let cur = STREAM_SLOTS[idx].id.load(Ordering::Acquire);
    if cur != stream_id {
        return true;
    }
    STREAM_SLOTS[idx].completed.load(Ordering::Acquire) >= epoch
}

/// One command buffer and its fence.
///
/// Upstream: `commands.zig:42  pub const Commands`.
pub struct Commands {
    pub dev: *const Device,
    pub pool: Handle,
    pub cmd: Handle,
    pub fence: Handle,
    /// A command buffer is begun and holds the dispatches and copies recorded
    /// since the last submission.
    pub recording: bool,
    /// Dispatches in the open command buffer; Pipeline.run submits when it
    /// reaches half a batch.
    pub pending: u32,
    /// Ranges the open command buffer's dispatches read or wrote since the
    /// last barrier; empty after a submission.
    pub hazards: Hazards,
    /// Set by the first successful submit, never cleared: a later begin
    /// records a fence barrier, even after a discard.
    pub submitted_before: bool,
    /// Set by a state-corrupting failure (signaled fence, invalid buffer,
    /// failed submit or wait): begin, submit refuse.
    pub poison: Option<Error>,
    /// Lazily claimed registry ID and monotonic recording epoch for fence-tied
    /// descriptor set leases.
    pub stream_id: u64,
    pub epoch: u64,
}

impl Commands {
    /// Stable non-zero stream ID for descriptor-set leasing; claimed lazily so
    /// test structs need no init call.
    ///
    /// Upstream: `commands.zig:66  pub fn streamId`.
    pub fn stream_id(&mut self) -> Result<u64, Error> {
        if self.stream_id == 0 {
            self.stream_id = claim_stream_slot()?;
        }
        Ok(self.stream_id)
    }

    fn finish_epoch(&mut self) {
        if self.stream_id != 0 {
            let idx = (self.stream_id & 0xff) as usize;
            STREAM_SLOTS[idx].completed.store(self.epoch, Ordering::Release);
        }
        self.epoch += 1;
    }

    /// Creates the pool, its command buffer and the fence.
    ///
    /// Upstream: `commands.zig:78  pub fn init`.
    pub fn init(dev: *const Device) -> Result<Commands, Error> {
        // SAFETY: the device pointer is owned by the caller for the duration.
        let dev = unsafe { &*dev };
        let api = dev.api;
        let create_pool = api.vk_create_command_pool.ok_or(Error::MissingSymbol)?;
        let alloc_buffers = api
            .vk_allocate_command_buffers
            .ok_or(Error::MissingSymbol)?;
        let create_fence = api.vk_create_fence.ok_or(Error::MissingSymbol)?;
        let pool_info = vk::VkCommandPoolCreateInfo {
            s_type: vk::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: dev.queue_family,
        };
        let mut pool: Handle = std::ptr::null_mut();
        // SAFETY: the create info and out handle are valid for the call.
        runtime::check(unsafe {
            create_pool(dev.handle, &pool_info, std::ptr::null(), &mut pool)
        })?;
        let alloc = vk::VkCommandBufferAllocateInfo {
            s_type: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            command_pool: pool,
            level: vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd: Handle = std::ptr::null_mut();
        if let Err(e) = runtime::check(unsafe {
            alloc_buffers(dev.handle, &alloc, &mut cmd)
        }) {
            if let Some(destroy) = api.vk_destroy_command_pool {
                // SAFETY: the pool was created above; free it after the failed alloc.
                unsafe { destroy(dev.handle, pool, std::ptr::null()) };
            }
            return Err(e);
        }
        let fence_info = vk::VkFenceCreateInfo {
            s_type: vk::VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
        };
        let mut fence: Handle = std::ptr::null_mut();
        runtime::check(unsafe {
            create_fence(dev.handle, &fence_info, std::ptr::null(), &mut fence)
        })?;
        Ok(Commands {
            dev,
            pool,
            cmd,
            fence,
            recording: false,
            pending: 0,
            hazards: Hazards::default(),
            submitted_before: false,
            poison: None,
            stream_id: 0,
            epoch: 1,
        })
    }

    /// Frees the pool, its command buffer and the fence after the last submit;
    /// dispatches never submitted are dropped.
    ///
    /// Upstream: `commands.zig:117  pub fn deinit`.
    pub fn deinit(&mut self) {
        // SAFETY: the device pointer was live through init and until here.
        let dev = unsafe { &*self.dev };
        if self.stream_id != 0 && self.poison.is_none() {
            let idx = (self.stream_id & 0xff) as usize;
            STREAM_SLOTS[idx].id.store(0, Ordering::Release);
        }
        if let Some(f) = dev.api.vk_destroy_fence {
            // SAFETY: the fence was created by init and is destroyed once.
            unsafe { f(dev.handle, self.fence, std::ptr::null()) };
        }
        if let Some(f) = dev.api.vk_destroy_command_pool {
            // SAFETY: the pool was created by init and is destroyed once.
            unsafe { f(dev.handle, self.pool, std::ptr::null()) };
        }
    }

    /// Drops unsubmitted records unrun. Call before freeing any buffer an open
    /// command buffer may reference.
    ///
    /// Upstream: `commands.zig:129  pub fn discard`.
    pub fn discard(&mut self) {
        if !self.recording {
            return;
        }
        // SAFETY: the device and command buffer are live.
        let dev = unsafe { &*self.dev };
        if let Some(f) = dev.api.vk_reset_command_buffer {
            // SAFETY: resetting the open command buffer; the result is ignored
            // on purpose because nothing recorded was ever submitted.
            unsafe { f(self.cmd, 0) };
        }
        self.recording = false;
        self.pending = 0;
        self.hazards.clear();
        if self.poison.is_none() {
            self.finish_epoch();
        }
    }

    /// The open command buffer; begun (and reset) only when nothing recorded
    /// earlier still waits for a submission.
    ///
    /// Upstream: `commands.zig:140  pub fn begin`.
    pub fn begin(&mut self) -> Result<Handle, Error> {
        if let Some(p) = self.poison {
            return Err(p);
        }
        if self.recording {
            return Ok(self.cmd);
        }
        self.hazards.clear();
        // SAFETY: the device pointer is live for the command stream's life.
        let dev = unsafe { &*self.dev };
        let reset = dev
            .api
            .vk_reset_command_buffer
            .ok_or(Error::MissingSymbol)?;
        // SAFETY: the command buffer was allocated on this device.
        runtime::check(unsafe { reset(self.cmd, 0) })?;
        let begin = dev
            .api
            .vk_begin_command_buffer
            .ok_or(Error::MissingSymbol)?;
        let info = vk::VkCommandBufferBeginInfo {
            s_type: vk::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: std::ptr::null(),
        };
        // SAFETY: the begin info references no stack data past the call.
        runtime::check(unsafe { begin(self.cmd, &info) })?;
        if self.submitted_before {
            dispatch_barrier(dev, self.cmd);
        }
        self.recording = true;
        Ok(self.cmd)
    }

    /// The open command buffer after a barrier that fences every dispatch run
    /// since the last one; for direct recorders.
    ///
    /// Upstream: `commands.zig:158  pub fn sync`.
    pub fn sync(&mut self) -> Result<Handle, Error> {
        let cmd = self.begin()?;
        if !self.hazards.empty() {
            // SAFETY: the device pointer is live for the command stream.
            let dev = unsafe { &*self.dev };
            dispatch_barrier(dev, cmd);
            self.hazards.clear();
        }
        Ok(cmd)
    }

    /// Submits what is recorded (nothing if none); `timeout_ns` covers the
    /// whole batch; Timeout and InFlight need `orExit`.
    ///
    /// Upstream: `commands.zig:168  pub fn submit`.
    pub fn submit(&mut self, timeout_ns: u64) -> Result<(), Error> {
        if let Some(p) = self.poison {
            return Err(p);
        }
        if !self.recording {
            return Ok(());
        }
        // SAFETY: the device pointer is live for the command stream.
        let dev = unsafe { &*self.dev };
        let api = dev.api;
        let end = api
            .vk_end_command_buffer
            .ok_or(Error::MissingSymbol)?;
        // SAFETY: the command buffer is recording and owned by this stream.
        let ended = unsafe { end(self.cmd) };
        if ended != vk::VK_SUCCESS {
            // Invalid after a failed end: poison the stream so no recording
            // begin reuses it.
            self.poison = Some(Error::CommandBufferInvalid);
            self.recording = false;
            if !cfg!(test) {
                eprintln!(
                    "vulkan: vkEndCommandBuffer returned {ended}; the command stream is poisoned"
                );
            }
            return Err(Error::CommandBufferInvalid);
        }
        self.recording = false;
        self.pending = 0;
        let cmd = self.cmd;
        let info = vk::VkSubmitInfo {
            s_type: vk::VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: std::ptr::null(),
            p_wait_dst_stage_mask: std::ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: std::ptr::null(),
        };
        let submit = api.vk_queue_submit.ok_or(Error::MissingSymbol)?;
        // SAFETY: the submit info references `cmd` for the duration of the call.
        let queued = unsafe { submit(dev.queue, 1, &info, self.fence) };
        if let Err(e) = submitted(queued) {
            // Submit refused with a buffer pending on this stream: poison, so
            // no begin resets it under the driver.
            if !cfg!(test) {
                eprintln!("vulkan: vkQueueSubmit returned {queued}");
            }
            self.poison = Some(e);
            return Err(e);
        }
        self.submitted_before = true;
        let wait = api.vk_wait_for_fences.ok_or(Error::MissingSymbol)?;
        let fence = self.fence;
        // SAFETY: the fence was submitted above and belongs to this device.
        let waited_on = unsafe { wait(dev.handle, 1, &fence, 1, timeout_ns) };
        if let Err(e) = waited(waited_on) {
            // The wait failed after a live submission: the fence may signal
            // later, so poison, not reset.
            if !cfg!(test) {
                eprintln!(
                    "vulkan: vkWaitForFences returned {waited_on} within {timeout_ns} ns of a submission"
                );
            }
            self.poison = Some(e);
            return Err(e);
        }
        let reset = api.vk_reset_fences.ok_or(Error::MissingSymbol)?;
        // SAFETY: the fence signaled above and belongs to this device.
        let reset_done = unsafe { reset(dev.handle, 1, &fence) };
        if reset_done != vk::VK_SUCCESS {
            // The fence stays signaled after a good wait: poison the stream;
            // orExit ends the process.
            self.poison = Some(Error::FencePoisoned);
            if !cfg!(test) {
                eprintln!(
                    "vulkan: vkResetFences returned {reset_done} after a signaled wait; the command stream is poisoned"
                );
            }
            return Err(Error::FencePoisoned);
        }
        self.finish_epoch();
        Ok(())
    }
}

/// Any failed submit may leave work in flight; terminate conservatively
/// instead of freeing its resources.
///
/// Upstream: `commands.zig:243  fn submitted`.
pub fn submitted(result: VkResult) -> Result<(), Error> {
    if result == vk::VK_SUCCESS {
        Ok(())
    } else {
        Err(Error::InFlight)
    }
}

/// After a submit, only a signalled fence proves the GPU is done with the
/// submission's resources.
///
/// Upstream: `commands.zig:251  fn waited`.
pub fn waited(result: VkResult) -> Result<(), Error> {
    match result {
        vk::VK_SUCCESS => Ok(()),
        vk::VK_TIMEOUT => Err(Error::Timeout),
        _ => Err(Error::InFlight),
    }
}

/// Work of unknown completion leaves the GPU owning its resources: exit now
/// (124 timeout, 1 otherwise), free nothing.
///
/// Upstream: `commands.zig:262  pub fn orExit`.
pub fn or_exit<T>(result: Result<T, Error>) -> Result<T, Error> {
    if let Err(e) = result {
        match e {
            Error::Timeout => std::process::exit(124),
            Error::InFlight | Error::FencePoisoned | Error::CommandBufferInvalid => {
                std::process::exit(1)
            }
            _ => return Err(e),
        }
    }
    result
}

/// One global memory dependency: `src_access` by `src_stage` made visible to
/// `dst_access` by `dst_stage`.
///
/// Upstream: `commands.zig:275  pub fn barrier`.
pub fn barrier(
    dev: &Device,
    cmd: Handle,
    src_stage: u32,
    src_access: u32,
    dst_stage: u32,
    dst_access: u32,
) {
    let b = vk::VkMemoryBarrier {
        s_type: vk::VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        p_next: std::ptr::null(),
        src_access_mask: src_access,
        dst_access_mask: dst_access,
    };
    if let Some(f) = dev.api.vk_cmd_pipeline_barrier {
        // SAFETY: the single barrier lives for the duration of the call.
        unsafe {
            f(
                cmd,
                src_stage,
                dst_stage,
                0,
                1,
                &b,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            )
        };
    }
}

/// The barrier after a dispatch: its shader writes are visible to a later
/// dispatch or copy.
///
/// Upstream: `commands.zig:287  pub fn dispatchBarrier`.
pub fn dispatch_barrier(dev: &Device, cmd: Handle) {
    let reads = vk::VK_ACCESS_SHADER_READ_BIT
        | vk::VK_ACCESS_SHADER_WRITE_BIT
        | vk::VK_ACCESS_TRANSFER_READ_BIT
        | vk::VK_ACCESS_TRANSFER_WRITE_BIT;
    let stages = vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk::VK_PIPELINE_STAGE_TRANSFER_BIT;
    barrier(
        dev,
        cmd,
        vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        vk::VK_ACCESS_SHADER_WRITE_BIT,
        stages,
        reads,
    );
}

/// Fill geometry requires nonzero 4-byte-aligned offset/length within the
/// buffer; host-tested.
///
/// Upstream: `commands.zig:297  pub fn fillRange`.
pub fn fill_range(buf_len: u64, offset: u64, len: u64) -> Result<(), Error> {
    if len == 0 || len % 4 != 0 || offset % 4 != 0 {
        return Err(Error::Misaligned);
    }
    memory::span(buf_len, offset, len)
}

/// Record a 4-byte little-endian fill in a caller-begun command buffer; `dst`
/// must be a device buffer from `dev`.
///
/// Upstream: `commands.zig:304  pub fn recordFill`.
pub fn record_fill(
    dev: &Device,
    cmd: Handle,
    dst: &Buffer,
    offset: u64,
    len: u64,
    value: u32,
) -> Result<(), Error> {
    // SAFETY: the buffer's device pointer is live while the buffer is.
    let buf_dev = unsafe { &*dst.dev };
    if !std::ptr::eq(buf_dev, dev) || dst.kind != Kind::Device {
        return Err(Error::Invalid);
    }
    fill_range(dst.len, offset, len)?;
    if let Some(f) = dev.api.vk_cmd_fill_buffer {
        // SAFETY: the range was checked inside `dst` and the command buffer is
        // caller-begun on this device.
        unsafe { f(cmd, dst.handle, offset, len, value) };
    }
    Ok(())
}

/// Fills `len` bytes of `dst` at `offset` with `value` inside the open command
/// buffer, with transfer barriers.
///
/// Upstream: `commands.zig:310  pub fn fillInBatch`.
pub fn fill_in_batch(
    cmds: &mut Commands,
    dst: &Buffer,
    offset: u64,
    len: u64,
    value: u32,
) -> Result<(), Error> {
    // SAFETY: the commands device pointer is live for the stream.
    let dev = unsafe { &*cmds.dev };
    // SAFETY: the buffer's device pointer is live while the buffer is.
    let buf_dev = unsafe { &*dst.dev };
    if !std::ptr::eq(buf_dev, dev) || dst.kind != Kind::Device {
        return Err(Error::Invalid);
    }
    fill_range(dst.len, offset, len)?;
    let cmd = cmds.begin()?;
    let range = [Range {
        buffer: dst.handle.addr(),
        start: offset,
        end: offset + len,
    }];
    if cmds.hazards.conflicts(&[], &range) {
        barrier(dev, cmd, GPU_STAGES, GPU_WRITES, GPU_STAGES, GPU_ACCESS);
        cmds.hazards.clear();
    }
    if let Some(f) = dev.api.vk_cmd_fill_buffer {
        // SAFETY: validated range inside the device buffer.
        unsafe { f(cmd, dst.handle, offset, len, value) };
    }
    barrier(dev, cmd, TRANSFER, TRANSFER_WRITE, GPU_STAGES, GPU_ACCESS);
    Ok(())
}

/// Vulkan guarantees `vkCmdUpdateBuffer` inline copies up to 64 KiB, 4-byte
/// aligned.
///
/// Upstream: `commands.zig:331  pub const max_inline_update`.
pub const MAX_INLINE_UPDATE: u64 = 65536;

/// Copies `bytes` inline into `dst` at `offset` inside the open command buffer
/// without staging or submitting.
///
/// Upstream: `commands.zig:334  pub fn updateInBatch`.
pub fn update_in_batch(
    cmds: &mut Commands,
    dst: &Buffer,
    offset: u64,
    bytes: &[u8],
) -> Result<(), Error> {
    // SAFETY: the commands device pointer is live for the stream.
    let dev = unsafe { &*cmds.dev };
    // SAFETY: the buffer's device pointer is live while the buffer is.
    let buf_dev = unsafe { &*dst.dev };
    if !std::ptr::eq(buf_dev, dev) || dst.kind != Kind::Device {
        return Err(Error::Invalid);
    }
    if bytes.len() as u64 > MAX_INLINE_UPDATE {
        return Err(Error::Invalid);
    }
    fill_range(dst.len, offset, bytes.len() as u64)?;
    let cmd = cmds.begin()?;
    let range = [Range {
        buffer: dst.handle.addr(),
        start: offset,
        end: offset + bytes.len() as u64,
    }];
    if cmds.hazards.conflicts(&[], &range) {
        barrier(dev, cmd, GPU_STAGES, GPU_WRITES, GPU_STAGES, GPU_ACCESS);
        cmds.hazards.clear();
    }
    if let Some(f) = dev.api.vk_cmd_update_buffer {
        // SAFETY: validated range and byte slice for the duration of the call.
        unsafe {
            f(
                cmd,
                dst.handle,
                offset,
                bytes.len() as u64,
                bytes.as_ptr() as *const c_void,
            )
        };
    }
    barrier(dev, cmd, TRANSFER, TRANSFER_WRITE, GPU_STAGES, GPU_ACCESS);
    Ok(())
}

fn device_copy_span(
    dst: &Buffer,
    dst_offset: u64,
    src: &Buffer,
    src_offset: u64,
    len: u64,
) -> Result<(), Error> {
    if len == 0 {
        return Err(Error::Invalid);
    }
    memory::span(dst.len, dst_offset, len)?;
    memory::span(src.len, src_offset, len)?;
    if dst.handle == src.handle
        && dst_offset < src_offset + len
        && src_offset < dst_offset + len
    {
        return Err(Error::Invalid);
    }
    Ok(())
}

/// Same-stream copies, including disjoint spans of the shared Qwen4 state
/// buffer.
///
/// Upstream: `commands.zig:360  pub fn copyInBatch`.
pub fn copy_in_batch(
    cmds: &mut Commands,
    dst: &Buffer,
    dst_offset: u64,
    src: &Buffer,
    src_offset: u64,
    len: u64,
) -> Result<(), Error> {
    // SAFETY: the commands device pointer is live for the stream.
    let dev = unsafe { &*cmds.dev };
    // SAFETY: the buffer device pointers are live while the buffers are.
    let dst_dev = unsafe { &*dst.dev };
    let src_dev = unsafe { &*src.dev };
    if !std::ptr::eq(dst_dev, dev)
        || !std::ptr::eq(src_dev, dev)
        || dst.kind != Kind::Device
        || src.kind != Kind::Device
    {
        return Err(Error::Invalid);
    }
    device_copy_span(dst, dst_offset, src, src_offset, len)?;
    let cmd = cmds.begin()?;
    barrier(
        dev,
        cmd,
        GPU_STAGES,
        GPU_WRITES,
        TRANSFER,
        TRANSFER_READ | TRANSFER_WRITE,
    );
    cmds.hazards.clear();
    let region = vk::VkBufferCopy {
        src_offset,
        dst_offset,
        size: len,
    };
    if let Some(f) = dev.api.vk_cmd_copy_buffer {
        // SAFETY: the copy range was validated inside both buffers.
        unsafe { f(cmd, src.handle, dst.handle, 1, &region) };
    }
    barrier(dev, cmd, TRANSFER, TRANSFER_WRITE, GPU_STAGES, GPU_ACCESS);
    Ok(())
}

/// Zeroes every device buffer in `buffers` on-GPU in a single submission.
///
/// Upstream: `commands.zig:384  pub fn zeroBuffers`.
pub fn zero_buffers(
    cmds: &mut Commands,
    buffers: &[&Buffer],
    timeout_ns: u64,
) -> Result<(), Error> {
    // SAFETY: the commands device pointer is live for the stream.
    let dev = unsafe { &*cmds.dev };
    for ptr in buffers {
        // SAFETY: the buffer device pointer is live while the buffer is.
        let buf_dev = unsafe { &*ptr.dev };
        if !std::ptr::eq(buf_dev, dev) || ptr.kind != Kind::Device {
            return Err(Error::Invalid);
        }
        fill_range(ptr.len, 0, ptr.len)?;
    }
    if buffers.is_empty() {
        return Ok(());
    }
    let cmd = cmds.begin()?;
    barrier(dev, cmd, GPU_STAGES, GPU_WRITES, GPU_STAGES, GPU_ACCESS);
    cmds.hazards.clear();
    if let Some(f) = dev.api.vk_cmd_fill_buffer {
        for ptr in buffers {
            // SAFETY: fill geometry was validated for each device buffer.
            unsafe { f(cmd, ptr.handle, 0, ptr.len, 0) };
        }
    }
    barrier(dev, cmd, TRANSFER, TRANSFER_WRITE, GPU_STAGES, GPU_ACCESS);
    cmds.submit(timeout_ns)
}

/// Fills `len` bytes of buffer `dst` at `offset` with `value`, after earlier
/// dispatches and copies; submits the batch.
///
/// Upstream: `commands.zig:406  pub fn fill`.
pub fn fill(
    cmds: &mut Commands,
    dst: &Buffer,
    offset: u64,
    len: u64,
    value: u32,
    timeout_ns: u64,
) -> Result<(), Error> {
    // SAFETY: the commands device pointer is live for the stream.
    let dev = unsafe { &*cmds.dev };
    // SAFETY: the buffer device pointer is live while the buffer is.
    let buf_dev = unsafe { &*dst.dev };
    if !std::ptr::eq(buf_dev, dev) || dst.kind != Kind::Device {
        return Err(Error::Invalid);
    }
    fill_range(dst.len, offset, len)?;
    let cmd = cmds.begin()?;
    barrier(dev, cmd, GPU_STAGES, GPU_WRITES, TRANSFER, TRANSFER_WRITE);
    if let Some(f) = dev.api.vk_cmd_fill_buffer {
        // SAFETY: validated range inside the device buffer.
        unsafe { f(cmd, dst.handle, offset, len, value) };
    }
    barrier(dev, cmd, TRANSFER, TRANSFER_WRITE, GPU_STAGES, GPU_ACCESS);
    cmds.submit(timeout_ns)
}

/// `fill(..., value = 0)`: the real device-side zero every family state uses.
///
/// Upstream: `commands.zig:421  pub fn zero`.
pub fn zero(
    cmds: &mut Commands,
    dst: &Buffer,
    offset: u64,
    len: u64,
    timeout_ns: u64,
) -> Result<(), Error> {
    fill(cmds, dst, offset, len, 0, timeout_ns)
}

const GPU_STAGES: u32 =
    vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk::VK_PIPELINE_STAGE_TRANSFER_BIT;
const GPU_WRITES: u32 = vk::VK_ACCESS_SHADER_WRITE_BIT | vk::VK_ACCESS_TRANSFER_WRITE_BIT;
const GPU_ACCESS: u32 = GPU_WRITES
    | vk::VK_ACCESS_SHADER_READ_BIT
    | vk::VK_ACCESS_TRANSFER_READ_BIT;
const TRANSFER: u32 = vk::VK_PIPELINE_STAGE_TRANSFER_BIT;
const TRANSFER_WRITE: u32 = vk::VK_ACCESS_TRANSFER_WRITE_BIT;
const TRANSFER_READ: u32 = vk::VK_ACCESS_TRANSFER_READ_BIT;

/// Both on `dev`, `buf` a device buffer, `staging` a separate staging buffer,
/// and the range inside `buf`.
///
/// Upstream: `commands.zig:444  pub fn operands`.
pub fn operands(
    dev: &Device,
    buf: &Buffer,
    staging: &Buffer,
    offset: u64,
    n: u64,
) -> Result<(), Error> {
    // SAFETY: both device pointers are live while the buffers are.
    let buf_dev = unsafe { &*buf.dev };
    let staging_dev = unsafe { &*staging.dev };
    if !std::ptr::eq(buf_dev, dev)
        || !std::ptr::eq(staging_dev, dev)
        || buf.kind != Kind::Device
        || staging.kind != Kind::Staging
    {
        return Err(Error::Invalid);
    }
    if buf.handle == staging.handle || staging.mapped.is_none() || staging.len == 0 {
        return Err(Error::Invalid);
    }
    memory::span(buf.len, offset, n)
}

/// `bytes` into `dst` at `offset` through `staging`, a chunk a submission;
/// later dispatches and copies see them.
///
/// Upstream: `commands.zig:452  pub fn upload`.
pub fn upload(
    cmds: &mut Commands,
    dst: &Buffer,
    offset: u64,
    staging: &mut Buffer,
    bytes: &[u8],
    timeout_ns: u64,
) -> Result<(), Error> {
    // SAFETY: the commands device pointer is live for the stream.
    let dev = unsafe { &*cmds.dev };
    operands(dev, dst, staging, offset, bytes.len() as u64)?;
    let mut done: usize = 0;
    while done < bytes.len() {
        let n = {
            let host = staging.bytes()?;
            let n = host.len().min(bytes.len() - done);
            host[..n].copy_from_slice(&bytes[done..done + n]);
            n
        };
        staging.flush()?;
        let cmd = cmds.begin()?;
        barrier(dev, cmd, GPU_STAGES, GPU_WRITES, TRANSFER, TRANSFER_WRITE);
        let region = vk::VkBufferCopy {
            src_offset: 0,
            dst_offset: offset + done as u64,
            size: n as u64,
        };
        if let Some(f) = dev.api.vk_cmd_copy_buffer {
            // SAFETY: staging and dst are distinct buffers on this device and
            // the chunk fits staging.
            unsafe { f(cmd, staging.handle, dst.handle, 1, &region) };
        }
        barrier(dev, cmd, TRANSFER, TRANSFER_WRITE, GPU_STAGES, GPU_ACCESS);
        cmds.submit(timeout_ns)?;
        done += n;
    }
    Ok(())
}

/// `out.len` bytes of `src` from `offset` through `staging`, after every
/// earlier dispatch or copy that wrote them.
///
/// Upstream: `commands.zig:478  pub fn download`.
pub fn download(
    cmds: &mut Commands,
    src: &Buffer,
    offset: u64,
    staging: &mut Buffer,
    out: &mut [u8],
    timeout_ns: u64,
) -> Result<(), Error> {
    // SAFETY: the commands device pointer is live for the stream.
    let dev = unsafe { &*cmds.dev };
    operands(dev, src, staging, offset, out.len() as u64)?;
    let mut done: usize = 0;
    while done < out.len() {
        let n = {
            let host = staging.bytes()?;
            host.len().min(out.len() - done)
        };
        let cmd = cmds.begin()?;
        barrier(
            dev,
            cmd,
            GPU_STAGES,
            GPU_WRITES,
            TRANSFER,
            TRANSFER_READ | TRANSFER_WRITE,
        );
        let region = vk::VkBufferCopy {
            src_offset: offset + done as u64,
            dst_offset: 0,
            size: n as u64,
        };
        if let Some(f) = dev.api.vk_cmd_copy_buffer {
            // SAFETY: src and staging are distinct buffers on this device and
            // the chunk fits staging.
            unsafe { f(cmd, src.handle, staging.handle, 1, &region) };
        }
        barrier(
            dev,
            cmd,
            TRANSFER,
            TRANSFER_WRITE,
            vk::VK_PIPELINE_STAGE_HOST_BIT,
            vk::VK_ACCESS_HOST_READ_BIT,
        );
        cmds.submit(timeout_ns)?;
        staging.invalidate()?;
        let host = staging.bytes()?;
        out[done..done + n].copy_from_slice(&host[..n]);
        done += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use std::ptr::without_provenance_mut;
    use std::sync::atomic::AtomicUsize;

    fn fake_buffer(dev: *const Device, handle: usize, len: u64, kind: Kind) -> Buffer {
        Buffer {
            dev,
            handle: without_provenance_mut(handle),
            memory: std::ptr::null_mut(),
            len,
            kind,
            mapped: None,
            coherent: false,
        }
    }

    /// Mirrors commands.zig:307: native Vulkan state copying accepts disjoint
    /// byte spans and refuses overlap and overrun.
    #[test]
    fn native_vulkan_state_copying_accepts_disjoint_byte_spans_and_refuses_overlap_and_overrun() {
        let dev = Device::default();
        let b = fake_buffer(&dev, 0x10, 64, Kind::Device);
        assert!(device_copy_span(&b, 2, &b, 16, 2).is_ok());
        assert_eq!(
            device_copy_span(&b, 8, &b, 10, 8),
            Err(Error::Invalid)
        );
        assert_eq!(
            device_copy_span(&b, 62, &b, 10, 4),
            Err(Error::OutOfRange)
        );
    }

    /// Mirrors commands.zig:397: only a successful submit and a signalled fence
    /// let the caller free a submission's resources.
    #[test]
    fn only_a_successful_submit_and_a_signalled_fence_let_the_caller_free_a_submissions_resources() {
        assert!(submitted(vk::VK_SUCCESS).is_ok());
        assert_eq!(
            submitted(vk::VK_ERROR_OUT_OF_HOST_MEMORY),
            Err(Error::InFlight)
        );
        assert_eq!(
            submitted(vk::VK_ERROR_OUT_OF_DEVICE_MEMORY),
            Err(Error::InFlight)
        );
        assert_eq!(submitted(vk::VK_ERROR_DEVICE_LOST), Err(Error::InFlight));
        assert_eq!(submitted(vk::VK_ERROR_UNKNOWN), Err(Error::InFlight));
        assert!(waited(vk::VK_SUCCESS).is_ok());
        assert_eq!(waited(vk::VK_TIMEOUT), Err(Error::Timeout));
        assert_eq!(
            waited(vk::VK_ERROR_OUT_OF_HOST_MEMORY),
            Err(Error::InFlight)
        );
        assert_eq!(waited(vk::VK_ERROR_DEVICE_LOST), Err(Error::InFlight));
        assert_eq!(waited(vk::VK_NOT_READY), Err(Error::InFlight));
    }

    /// Mirrors commands.zig:410: discard drops the open command buffer's
    /// records and clears the batch state.
    #[test]
    fn discard_drops_the_open_command_buffers_records_and_clears_the_batch_state() {
        static RESETS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn reset(_: Handle, _: u32) -> VkResult {
            RESETS.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        RESETS.store(0, Ordering::Relaxed);
        let mut dev = Device::default();
        dev.api.vk_reset_command_buffer = Some(reset);
        let mut cmds = Commands {
            dev: &dev,
            pool: std::ptr::null_mut(),
            cmd: without_provenance_mut(0x1000),
            fence: std::ptr::null_mut(),
            recording: true,
            pending: 7,
            hazards: Hazards::default(),
            submitted_before: false,
            poison: None,
            stream_id: 0,
            epoch: 1,
        };
        cmds.discard();
        assert_eq!(RESETS.load(Ordering::Relaxed), 1);
        assert!(!cmds.recording);
        assert_eq!(cmds.pending, 0);
        cmds.discard(); // nothing recording: no second reset call
        assert_eq!(RESETS.load(Ordering::Relaxed), 1);
    }

    /// Mirrors commands.zig:431: a failed reset still clears the batch state,
    /// and reuse fails without recording or submitting.
    #[test]
    fn a_failed_reset_still_clears_the_batch_state_and_reuse_fails_without_recording_or_submitting() {
        static RESETS: AtomicUsize = AtomicUsize::new(0);
        static BEGINS: AtomicUsize = AtomicUsize::new(0);
        static SUBMITS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn reset(_: Handle, _: u32) -> VkResult {
            RESETS.fetch_add(1, Ordering::Relaxed);
            vk::VK_ERROR_OUT_OF_DEVICE_MEMORY
        }
        unsafe extern "C" fn begin(
            _: Handle,
            _: *const vk::VkCommandBufferBeginInfo,
        ) -> VkResult {
            BEGINS.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn submit(
            _: Handle,
            _: u32,
            _: *const vk::VkSubmitInfo,
            _: Handle,
        ) -> VkResult {
            SUBMITS.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        RESETS.store(0, Ordering::Relaxed);
        BEGINS.store(0, Ordering::Relaxed);
        SUBMITS.store(0, Ordering::Relaxed);
        let mut dev = Device::default();
        dev.api.vk_reset_command_buffer = Some(reset);
        dev.api.vk_begin_command_buffer = Some(begin);
        dev.api.vk_queue_submit = Some(submit);
        let mut cmds = Commands {
            dev: &dev,
            pool: std::ptr::null_mut(),
            cmd: without_provenance_mut(0x1000),
            fence: std::ptr::null_mut(),
            recording: true,
            pending: 7,
            hazards: Hazards::default(),
            submitted_before: false,
            poison: None,
            stream_id: 0,
            epoch: 1,
        };
        // Discard ignores the reset result on purpose: nothing recorded was
        // ever submitted.
        cmds.discard();
        assert_eq!(RESETS.load(Ordering::Relaxed), 1);
        assert!(!cmds.recording);
        assert_eq!(cmds.pending, 0);
        // Submit is a no-op while not recording, and a failed begin reset adds
        // no record.
        assert!(cmds.submit(0).is_ok());
        assert_eq!(SUBMITS.load(Ordering::Relaxed), 0);
        assert_eq!(cmds.begin().err(), Some(Error::OutOfMemory));
        assert_eq!(RESETS.load(Ordering::Relaxed), 2);
        assert_eq!(BEGINS.load(Ordering::Relaxed), 0);
        assert!(!cmds.recording);
    }

    /// Mirrors commands.zig:470: a vkResetFences failure after a signaled wait
    /// poisons the stream terminally.
    #[test]
    fn a_vkresetfences_failure_after_a_signaled_wait_poisons_the_stream_terminally() {
        static ENDS: AtomicUsize = AtomicUsize::new(0);
        static QUEUES: AtomicUsize = AtomicUsize::new(0);
        static WAITS: AtomicUsize = AtomicUsize::new(0);
        static RESETS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn end(_: Handle) -> VkResult {
            ENDS.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn queue_submit(
            _: Handle,
            _: u32,
            _: *const vk::VkSubmitInfo,
            _: Handle,
        ) -> VkResult {
            QUEUES.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn wait(
            _: Handle,
            _: u32,
            _: *const Handle,
            _: u32,
            _: u64,
        ) -> VkResult {
            WAITS.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn reset(_: Handle, _: u32, _: *const Handle) -> VkResult {
            RESETS.fetch_add(1, Ordering::Relaxed);
            vk::VK_ERROR_OUT_OF_DEVICE_MEMORY
        }
        ENDS.store(0, Ordering::Relaxed);
        QUEUES.store(0, Ordering::Relaxed);
        WAITS.store(0, Ordering::Relaxed);
        RESETS.store(0, Ordering::Relaxed);
        let mut dev = Device::default();
        dev.api.vk_end_command_buffer = Some(end);
        dev.api.vk_queue_submit = Some(queue_submit);
        dev.api.vk_wait_for_fences = Some(wait);
        dev.api.vk_reset_fences = Some(reset);
        dev.handle = without_provenance_mut(0x2000);
        dev.queue = without_provenance_mut(0x3000);
        let mut cmds = Commands {
            dev: &dev,
            pool: std::ptr::null_mut(),
            cmd: without_provenance_mut(0x1000),
            fence: without_provenance_mut(0x4000),
            recording: true,
            pending: 3,
            hazards: Hazards::default(),
            submitted_before: false,
            poison: None,
            stream_id: 0,
            epoch: 1,
        };
        // The fence is signaled after a good wait: a failed reset is terminal,
        // and no submit may reuse it.
        assert_eq!(cmds.submit(0), Err(Error::FencePoisoned));
        assert_eq!(QUEUES.load(Ordering::Relaxed), 1);
        assert_eq!(WAITS.load(Ordering::Relaxed), 1);
        assert_eq!(RESETS.load(Ordering::Relaxed), 1);
        assert!(!cmds.recording);
        cmds.pending = 3; // pretend records arrived after the poisoning
        assert_eq!(cmds.submit(0), Err(Error::FencePoisoned));
        assert_eq!(QUEUES.load(Ordering::Relaxed), 1); // no second submission ever reached the queue
    }

    /// Mirrors commands.zig:516: a failed vkEndCommandBuffer poisons the
    /// stream: a caught error cannot reach a recording begin.
    #[test]
    fn a_failed_vkendcommandbuffer_poisons_the_stream_a_caught_error_cannot_reach_a_recording_begin() {
        static ENDS: AtomicUsize = AtomicUsize::new(0);
        static BEGINS: AtomicUsize = AtomicUsize::new(0);
        static QUEUES: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn end(_: Handle) -> VkResult {
            ENDS.fetch_add(1, Ordering::Relaxed);
            vk::VK_ERROR_OUT_OF_DEVICE_MEMORY
        }
        unsafe extern "C" fn begin(
            _: Handle,
            _: *const vk::VkCommandBufferBeginInfo,
        ) -> VkResult {
            BEGINS.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        unsafe extern "C" fn queue_submit(
            _: Handle,
            _: u32,
            _: *const vk::VkSubmitInfo,
            _: Handle,
        ) -> VkResult {
            QUEUES.fetch_add(1, Ordering::Relaxed);
            vk::VK_SUCCESS
        }
        ENDS.store(0, Ordering::Relaxed);
        BEGINS.store(0, Ordering::Relaxed);
        QUEUES.store(0, Ordering::Relaxed);
        let mut dev = Device::default();
        dev.api.vk_end_command_buffer = Some(end);
        dev.api.vk_begin_command_buffer = Some(begin);
        dev.api.vk_queue_submit = Some(queue_submit);
        dev.handle = without_provenance_mut(0x2000);
        dev.queue = without_provenance_mut(0x3000);
        let mut cmds = Commands {
            dev: &dev,
            pool: std::ptr::null_mut(),
            cmd: without_provenance_mut(0x1000),
            fence: without_provenance_mut(0x4000),
            recording: true,
            pending: 5,
            hazards: Hazards::default(),
            submitted_before: false,
            poison: None,
            stream_id: 0,
            epoch: 1,
        };
        // A gate wrapper catches this and continues: the buffer is invalid and
        // must never be handed out again.
        assert_eq!(cmds.submit(0), Err(Error::CommandBufferInvalid));
        assert_eq!(ENDS.load(Ordering::Relaxed), 1);
        assert_eq!(QUEUES.load(Ordering::Relaxed), 0);
        assert!(!cmds.recording);
        // The caught-and-continued path: begin must refuse, not return the
        // invalid open buffer.
        assert_eq!(cmds.begin(), Err(Error::CommandBufferInvalid));
        assert_eq!(BEGINS.load(Ordering::Relaxed), 0);
        // And submit refuses without queueing the poisoned records.
        assert_eq!(cmds.submit(0), Err(Error::CommandBufferInvalid));
        assert_eq!(QUEUES.load(Ordering::Relaxed), 0);
    }

    /// Mirrors commands.zig:558: fill geometry refuses torn, empty and
    /// out-of-range fills.
    #[test]
    fn fill_geometry_refuses_torn_empty_and_out_of_range_fills() {
        assert!(fill_range(4096, 0, 4096).is_ok());
        assert!(fill_range(4096, 12, 1024).is_ok());
        assert_eq!(fill_range(4096, 0, 0), Err(Error::Misaligned)); // empty
        assert_eq!(fill_range(4096, 2, 1024), Err(Error::Misaligned));
        assert_eq!(fill_range(4096, 0, 6), Err(Error::Misaligned));
        assert_eq!(fill_range(4096, 8, 4096), Err(Error::OutOfRange));
        assert_eq!(fill_range(0, 0, 4), Err(Error::OutOfRange));
    }

    /// Mirrors commands.zig:568: staged transfers refuse foreign devices, wrong
    /// kinds, aliasing and ranges past the buffer.
    #[test]
    fn staged_transfers_refuse_foreign_devices_wrong_kinds_aliasing_and_ranges_past_the_buffer() {
        // operand identities only: nothing here is dereferenced or reaches Vulkan
        let dev = Device::default();
        let other = Device::default();
        let devp = &dev as *const Device;
        let otherp = &other as *const Device;
        let host = 0x3000usize as *mut u8;
        let buf = Buffer {
            dev: devp,
            handle: without_provenance_mut(0x10),
            memory: without_provenance_mut(0x20),
            len: 4096,
            kind: Kind::Device,
            mapped: None,
            coherent: false,
        };
        let staging = Buffer {
            dev: devp,
            handle: without_provenance_mut(0x30),
            memory: without_provenance_mut(0x40),
            len: 1027,
            kind: Kind::Staging,
            mapped: Some(host),
            coherent: true,
        };
        assert!(operands(&dev, &buf, &staging, 0, 4096).is_ok());
        assert!(operands(&dev, &buf, &staging, 13, 4083).is_ok());
        assert_eq!(
            operands(&dev, &buf, &staging, 13, 4084),
            Err(Error::OutOfRange)
        );
        assert_eq!(
            operands(&dev, &buf, &staging, 4097, 0),
            Err(Error::OutOfRange)
        );
        assert_eq!(
            operands(&other, &buf, &staging, 0, 4),
            Err(Error::Invalid)
        );
        let mut foreign = staging;
        foreign.dev = otherp;
        assert_eq!(
            operands(&dev, &buf, &foreign, 0, 4),
            Err(Error::Invalid)
        );
        assert_eq!(
            operands(&dev, &staging, &staging, 0, 4),
            Err(Error::Invalid)
        );
        assert_eq!(
            operands(&dev, &buf, &buf, 0, 4),
            Err(Error::Invalid)
        );
        let mut same = staging;
        same.handle = buf.handle;
        assert_eq!(operands(&dev, &buf, &same, 0, 4), Err(Error::Invalid));
        let mut unmapped = staging;
        unmapped.mapped = None;
        assert_eq!(
            operands(&dev, &buf, &unmapped, 0, 4),
            Err(Error::Invalid)
        );
        let mut empty = staging;
        empty.len = 0;
        assert_eq!(operands(&dev, &buf, &empty, 0, 4), Err(Error::Invalid));
    }
}
