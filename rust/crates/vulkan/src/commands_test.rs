#![allow(clippy::field_reassign_with_default)]
//! Host tests for the submit, fence-wait and begin paths of `Commands`:
//! poisoning and the barrier owed to a submission.
//!
//! Port of `zig/src/vulkan/commands_test.zig` (277 lines).

use crate::commands::{self, Commands};
use crate::device::{Device, DeviceApi};
use crate::hazard::{Hazards, Range};
use crate::memory::{Buffer, Kind};
use crate::runtime::Error;
use crate::vk::{self, Handle, VkResult};
use std::ptr::without_provenance_mut;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

fn empty_cmds(dev: *const Device) -> Commands {
    Commands {
        dev,
        pool: std::ptr::null_mut(),
        cmd: without_provenance_mut(0x1000),
        fence: without_provenance_mut(0x4000),
        recording: false,
        pending: 0,
        hazards: Hazards::default(),
        submitted_before: false,
        poison: None,
        stream_id: 0,
        epoch: 1,
    }
}

/// Mirrors commands_test.zig:9: a failed vkQueueSubmit poisons the stream: a
/// caught error cannot reset a pending buffer.
#[test]
fn a_failed_vkqueuesubmit_poisons_the_stream_a_caught_error_cannot_reset_a_pending_buffer() {
    static ENDS: AtomicUsize = AtomicUsize::new(0);
    static BEGINS: AtomicUsize = AtomicUsize::new(0);
    static QUEUES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn end(_: Handle) -> VkResult {
        ENDS.fetch_add(1, Ordering::Relaxed);
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn begin(_: Handle, _: *const vk::VkCommandBufferBeginInfo) -> VkResult {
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
        vk::VK_ERROR_OUT_OF_DEVICE_MEMORY
    }
    let mut dev = Device::default();
    dev.api.vk_end_command_buffer = Some(end);
    dev.api.vk_begin_command_buffer = Some(begin);
    dev.api.vk_queue_submit = Some(queue_submit);
    dev.handle = without_provenance_mut(0x2000);
    dev.queue = without_provenance_mut(0x3000);
    let mut cmds = empty_cmds(&dev);
    cmds.recording = true;
    cmds.pending = 5;
    // runAll catches the escaped error into a FAIL verdict: the pending
    // records must not be reset by a later begin.
    assert_eq!(cmds.submit(0), Err(Error::InFlight));
    assert_eq!(QUEUES.load(Ordering::Relaxed), 1);
    assert!(!cmds.recording);
    assert_eq!(cmds.begin(), Err(Error::InFlight));
    assert_eq!(BEGINS.load(Ordering::Relaxed), 0);
    assert_eq!(cmds.submit(0), Err(Error::InFlight));
    assert_eq!(QUEUES.load(Ordering::Relaxed), 1); // the poisoned stream never queues again
}

/// Mirrors commands_test.zig:48: a failed fence wait poisons the stream: a
/// caught Timeout cannot reset a buffer the GPU still owns.
#[test]
fn a_failed_fence_wait_poisons_the_stream_a_caught_timeout_cannot_reset_a_buffer_the_gpu_still_owns()
{
    static ENDS: AtomicUsize = AtomicUsize::new(0);
    static BEGINS: AtomicUsize = AtomicUsize::new(0);
    static QUEUES: AtomicUsize = AtomicUsize::new(0);
    static WAITS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn end(_: Handle) -> VkResult {
        ENDS.fetch_add(1, Ordering::Relaxed);
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn begin(_: Handle, _: *const vk::VkCommandBufferBeginInfo) -> VkResult {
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
    unsafe extern "C" fn wait(
        _: Handle,
        _: u32,
        _: *const Handle,
        _: u32,
        _: u64,
    ) -> VkResult {
        WAITS.fetch_add(1, Ordering::Relaxed);
        vk::VK_TIMEOUT
    }
    let mut dev = Device::default();
    dev.api.vk_end_command_buffer = Some(end);
    dev.api.vk_begin_command_buffer = Some(begin);
    dev.api.vk_queue_submit = Some(queue_submit);
    dev.api.vk_wait_for_fences = Some(wait);
    dev.handle = without_provenance_mut(0x2000);
    dev.queue = without_provenance_mut(0x3000);
    let mut cmds = empty_cmds(&dev);
    cmds.recording = true;
    cmds.pending = 5;
    // The work may still run: a timed-out fence wait must not let a begin
    // reset the buffer (GDN's caught Timeout).
    assert_eq!(cmds.submit(0), Err(Error::Timeout));
    assert_eq!(QUEUES.load(Ordering::Relaxed), 1);
    assert_eq!(WAITS.load(Ordering::Relaxed), 1);
    assert!(!cmds.recording);
    assert_eq!(cmds.begin(), Err(Error::Timeout));
    assert_eq!(BEGINS.load(Ordering::Relaxed), 0);
    assert_eq!(cmds.submit(0), Err(Error::Timeout));
    assert_eq!(QUEUES.load(Ordering::Relaxed), 1);
    assert_eq!(WAITS.load(Ordering::Relaxed), 1);
}

/// Mirrors commands_test.zig:95: a batch begun after a submission starts with
/// one barrier that fences the earlier batch.
#[test]
fn a_batch_begun_after_a_submission_starts_with_one_barrier_that_fences_the_earlier_batch() {
    static BARRIERS: AtomicUsize = AtomicUsize::new(0);
    static BEGINS: AtomicUsize = AtomicUsize::new(0);
    static QUEUES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn begin(_: Handle, _: *const vk::VkCommandBufferBeginInfo) -> VkResult {
        BEGINS.fetch_add(1, Ordering::Relaxed);
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn reset(_: Handle, _: u32) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn end(_: Handle) -> VkResult {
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
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn reset_fences(_: Handle, _: u32, _: *const Handle) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn barrier(
        _: Handle,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: *const vk::VkMemoryBarrier,
        _: u32,
        _: *const core::ffi::c_void,
        _: u32,
        _: *const core::ffi::c_void,
    ) {
        BARRIERS.fetch_add(1, Ordering::Relaxed);
    }
    let mut api = DeviceApi::default();
    api.vk_reset_command_buffer = Some(reset);
    api.vk_begin_command_buffer = Some(begin);
    api.vk_end_command_buffer = Some(end);
    api.vk_queue_submit = Some(queue_submit);
    api.vk_wait_for_fences = Some(wait);
    api.vk_reset_fences = Some(reset_fences);
    api.vk_cmd_pipeline_barrier = Some(barrier);
    let mut dev = Device::default();
    dev.api = api;
    dev.handle = without_provenance_mut(0x2000);
    dev.queue = without_provenance_mut(0x3000);
    let mut cmds = empty_cmds(&dev);
    // The first batch has no earlier submission, so its begin records no
    // barrier.
    assert!(cmds.begin().is_ok());
    assert_eq!(BARRIERS.load(Ordering::Relaxed), 0);
    assert!(cmds.submit(0).is_ok());
    // The next batch opens with exactly one barrier that fences the submitted
    // batch.
    assert!(cmds.begin().is_ok());
    assert_eq!(BARRIERS.load(Ordering::Relaxed), 1);
    // A begin on an open batch returns it unchanged and records nothing more.
    assert!(cmds.begin().is_ok());
    assert_eq!(BARRIERS.load(Ordering::Relaxed), 1);
    assert!(cmds.submit(0).is_ok());
    assert_eq!(QUEUES.load(Ordering::Relaxed), 2);
    assert!(cmds.begin().is_ok());
    assert_eq!(BARRIERS.load(Ordering::Relaxed), 2);
    assert_eq!(BEGINS.load(Ordering::Relaxed), 3);
}

/// Mirrors commands_test.zig:154: a discarded batch keeps the barrier owed to
/// the submission before it.
#[test]
fn a_discarded_batch_keeps_the_barrier_owed_to_the_submission_before_it() {
    static BARRIERS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn reset(_: Handle, _: u32) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn begin(_: Handle, _: *const vk::VkCommandBufferBeginInfo) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn end(_: Handle) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn queue_submit(
        _: Handle,
        _: u32,
        _: *const vk::VkSubmitInfo,
        _: Handle,
    ) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn wait(
        _: Handle,
        _: u32,
        _: *const Handle,
        _: u32,
        _: u64,
    ) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn reset_fences(_: Handle, _: u32, _: *const Handle) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn barrier(
        _: Handle,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: *const vk::VkMemoryBarrier,
        _: u32,
        _: *const core::ffi::c_void,
        _: u32,
        _: *const core::ffi::c_void,
    ) {
        BARRIERS.fetch_add(1, Ordering::Relaxed);
    }
    let mut api = DeviceApi::default();
    api.vk_reset_command_buffer = Some(reset);
    api.vk_begin_command_buffer = Some(begin);
    api.vk_end_command_buffer = Some(end);
    api.vk_queue_submit = Some(queue_submit);
    api.vk_wait_for_fences = Some(wait);
    api.vk_reset_fences = Some(reset_fences);
    api.vk_cmd_pipeline_barrier = Some(barrier);
    let mut dev = Device::default();
    dev.api = api;
    dev.handle = without_provenance_mut(0x2000);
    dev.queue = without_provenance_mut(0x3000);
    let mut cmds = empty_cmds(&dev);
    assert!(cmds.begin().is_ok());
    assert!(cmds.submit(0).is_ok());
    // Batch B opens after A is submitted, then is discarded unsubmitted: its
    // barrier never runs.
    assert!(cmds.begin().is_ok());
    cmds.discard();
    // Batch C still owes the fence for A, so it records its own barrier.
    assert!(cmds.begin().is_ok());
    assert_eq!(BARRIERS.load(Ordering::Relaxed), 2);
}

/// Mirrors commands_test.zig:202: fillInBatch, updateInBatch and zeroBuffers
/// batch transfer writes safely.
#[test]
fn fillinbatch_updateinbatch_and_zerobuffers_batch_transfer_writes_safely() {
    static BARRIERS: AtomicUsize = AtomicUsize::new(0);
    static FILLS: AtomicUsize = AtomicUsize::new(0);
    static UPDATES: AtomicUsize = AtomicUsize::new(0);
    static SUBMITS: AtomicUsize = AtomicUsize::new(0);
    static DST_STAGES: [AtomicU32; 4] = [
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU32::new(0),
    ];
    unsafe extern "C" fn ok_cmd(_: Handle) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn ok_reset(_: Handle, _: u32) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn ok_begin(_: Handle, _: *const vk::VkCommandBufferBeginInfo) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn ok_wait(
        _: Handle,
        _: u32,
        _: *const Handle,
        _: u32,
        _: u64,
    ) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn ok_fence(_: Handle, _: u32, _: *const Handle) -> VkResult {
        vk::VK_SUCCESS
    }
    unsafe extern "C" fn pb(
        _: Handle,
        _: u32,
        dst: u32,
        _: u32,
        _: u32,
        _: *const vk::VkMemoryBarrier,
        _: u32,
        _: *const core::ffi::c_void,
        _: u32,
        _: *const core::ffi::c_void,
    ) {
        let n = BARRIERS.load(Ordering::Relaxed);
        if n < 4 {
            DST_STAGES[n].store(dst, Ordering::Relaxed);
        }
        BARRIERS.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "C" fn fill_buf(_: Handle, _: Handle, _: u64, _: u64, _: u32) {
        FILLS.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "C" fn update_buf(_: Handle, _: Handle, _: u64, _: u64, _: *const core::ffi::c_void) {
        UPDATES.fetch_add(1, Ordering::Relaxed);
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
    let mut api = DeviceApi::default();
    api.vk_reset_command_buffer = Some(ok_reset);
    api.vk_begin_command_buffer = Some(ok_begin);
    api.vk_end_command_buffer = Some(ok_cmd);
    api.vk_cmd_pipeline_barrier = Some(pb);
    api.vk_cmd_fill_buffer = Some(fill_buf);
    api.vk_cmd_update_buffer = Some(update_buf);
    api.vk_queue_submit = Some(submit);
    api.vk_wait_for_fences = Some(ok_wait);
    api.vk_reset_fences = Some(ok_fence);
    let mut dev = Device::default();
    dev.api = api;
    dev.handle = without_provenance_mut(0x2000);
    dev.queue = without_provenance_mut(0x3000);
    let mut cmds = empty_cmds(&dev);
    let a = Buffer {
        dev: &dev,
        handle: without_provenance_mut(0x10),
        memory: std::ptr::null_mut(),
        len: 256,
        kind: Kind::Device,
        mapped: None,
        coherent: false,
    };
    let b = Buffer {
        dev: &dev,
        handle: without_provenance_mut(0x20),
        memory: std::ptr::null_mut(),
        len: 128,
        kind: Kind::Device,
        mapped: None,
        coherent: false,
    };
    let bad = Buffer {
        dev: &dev,
        handle: without_provenance_mut(0x30),
        memory: std::ptr::null_mut(),
        len: 6,
        kind: Kind::Device,
        mapped: None,
        coherent: false,
    };
    assert!(cmds.begin().is_ok());
    cmds.hazards.add(
        &[],
        &[Range {
            buffer: 0x20,
            start: 0,
            end: 64,
        }],
    );
    assert!(commands::fill_in_batch(&mut cmds, &a, 0, 4, 7).is_ok());
    assert_eq!(FILLS.load(Ordering::Relaxed), 1);
    assert_eq!(BARRIERS.load(Ordering::Relaxed), 1);
    assert!(!cmds.hazards.empty());
    cmds.hazards.add(
        &[Range {
            buffer: 0x10,
            start: 0,
            end: 8,
        }],
        &[],
    );
    let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
    assert!(commands::update_in_batch(&mut cmds, &a, 0, &bytes).is_ok());
    assert_eq!(UPDATES.load(Ordering::Relaxed), 1);
    assert_eq!(BARRIERS.load(Ordering::Relaxed), 3);
    assert_eq!(
        DST_STAGES[1].load(Ordering::Relaxed),
        vk::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk::VK_PIPELINE_STAGE_TRANSFER_BIT
    );
    assert!(cmds.hazards.empty());
    assert_eq!(SUBMITS.load(Ordering::Relaxed), 0);
    let big = vec![0u8; (commands::MAX_INLINE_UPDATE + 4) as usize];
    assert_eq!(
        commands::update_in_batch(&mut cmds, &a, 0, &big),
        Err(Error::Invalid)
    );
    assert_eq!(
        commands::zero_buffers(&mut cmds, &[&a, &bad], 0),
        Err(Error::Misaligned)
    );
    assert_eq!(FILLS.load(Ordering::Relaxed), 1);
    assert!(commands::zero_buffers(&mut cmds, &[&a, &b], 0).is_ok());
    assert_eq!(FILLS.load(Ordering::Relaxed), 3);
    assert_eq!(SUBMITS.load(Ordering::Relaxed), 1);
}
