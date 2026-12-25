//! Metal counter sampling; owned resources must outlive every command buffer
//! using them.
//!
//! Port of `zig/src/metal/counters.zig` (217 lines): the device capability
//! query, GPU/CPU clock calibration samples, the timestamp sample buffer, the
//! reusable compute-pass descriptor and the counter fence.
//!
//! The `metal` crate supplies the owned wrappers where it has them (counter
//! descriptor, sample buffer, compute encoder sampling, fence, timestamp
//! sampling); the few remaining selectors (counter-set/counter names and the
//! retained `NSData` resolve result) are messaged here with minimal unsafe.

use ::objc::{class, msg_send, sel, sel_impl};
use metal::foreign_types::ForeignType;

use crate::device::Device;
use crate::encoder::Encoder;
use crate::objc::Id;

/// Upstream `error_value`: the "no counter sample" sentinel.
pub const ERROR_VALUE: u64 = u64::MAX;
/// Upstream `max_samples`.
pub const MAX_SAMPLES: usize = 131072;
const MAX_COUNTER_SETS: usize = 64;

/// Upstream counters.zig:12 TimestampResult.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimestampResult {
    pub timestamp: u64,
}

/// Upstream counters.zig:13 SamplingPoint.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingPoint {
    Stage = 0,
    Draw = 1,
    Dispatch = 2,
    TileDispatch = 3,
    Blit = 4,
}

/// Upstream counters.zig:14 Mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Unsupported,
    Dispatch,
    Stage,
}

/// Upstream counters.zig:15 ClockSample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockSample {
    pub cpu: u64,
    pub gpu: u64,
}

/// Upstream counters.zig:17 Capability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capability {
    pub timestamp_set: bool,
    pub timestamp_counter: bool,
    pub clock_calibration: bool,
    pub stage_boundary: bool,
    pub dispatch_boundary: bool,
}

impl Capability {
    /// Prefer dispatch sampling; refuse when the timestamp data is missing.
    ///
    /// Upstream counters.zig:24 Capability.mode.
    pub fn mode(self) -> Mode {
        if !self.timestamp_set || !self.timestamp_counter || !self.clock_calibration {
            return Mode::Unsupported;
        }
        if self.dispatch_boundary {
            return Mode::Dispatch;
        }
        if self.stage_boundary {
            return Mode::Stage;
        }
        Mode::Unsupported
    }
}

/// The inferred error set of counters.zig's APIs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CounterError {
    InvalidSampleCount,
    UnsupportedGpuCounters,
    CounterSampleBufferCreationFailed,
    CounterSampleIndexOutOfBounds,
    CounterResolveFailed,
    InvalidCounterResultLength,
    CounterPassCreationFailed,
    CounterEncoderCreationFailed,
    CounterFenceCreationFailed,
}

impl std::fmt::Display for CounterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CounterError::InvalidSampleCount => "InvalidSampleCount",
            CounterError::UnsupportedGpuCounters => "UnsupportedGpuCounters",
            CounterError::CounterSampleBufferCreationFailed => "CounterSampleBufferCreationFailed",
            CounterError::CounterSampleIndexOutOfBounds => "CounterSampleIndexOutOfBounds",
            CounterError::CounterResolveFailed => "CounterResolveFailed",
            CounterError::InvalidCounterResultLength => "InvalidCounterResultLength",
            CounterError::CounterPassCreationFailed => "CounterPassCreationFailed",
            CounterError::CounterEncoderCreationFailed => "CounterEncoderCreationFailed",
            CounterError::CounterFenceCreationFailed => "CounterFenceCreationFailed",
        })
    }
}

impl std::error::Error for CounterError {}

unsafe extern "C" {
    static MTLCommonCounterSetTimestamp: Id;
    static MTLCommonCounterTimestamp: Id;
}

fn timestamp_set_constant() -> Id {
    // Safety: an Apple Metal framework NSString constant, immutable for the
    // process lifetime.
    unsafe { MTLCommonCounterSetTimestamp }
}

fn timestamp_counter_constant() -> Id {
    // Safety: an Apple Metal framework NSString constant, immutable for the
    // process lifetime.
    unsafe { MTLCommonCounterTimestamp }
}

fn timestamp_set(dev: &Device) -> Option<metal::CounterSet> {
    let sets = dev.0.counter_sets();
    if sets.len() > MAX_COUNTER_SETS {
        return None;
    }
    let wanted = timestamp_set_constant();
    for set in sets {
        let set_id = set.as_ptr() as Id;
        // Safety: `set` is a live CounterSet; its name is an NSString.
        let name: Id = unsafe { msg_send![set_id, name] };
        // Safety: both are NSString objects (name may be nil; msg to nil is false).
        let equal: bool = unsafe { msg_send![name, isEqualToString: wanted] };
        if equal {
            return Some(set);
        }
    }
    None
}

fn has_timestamp(set: &metal::CounterSet) -> bool {
    let set_id = set.as_ptr() as Id;
    let wanted = timestamp_counter_constant();
    // Safety: `set` is a live CounterSet; its counters is an NSArray of MTLCounters.
    let counters: Id = unsafe { msg_send![set_id, counters] };
    // Safety: a live NSArray (or nil); count is 0 for nil.
    let count: usize = unsafe { msg_send![counters, count] };
    if count > MAX_COUNTER_SETS {
        return false;
    }
    for i in 0..count {
        // Safety: index within the array's count.
        let counter: Id = unsafe { msg_send![counters, objectAtIndex: i] };
        // Safety: a live MTLCounter; its name is an NSString.
        let name: Id = unsafe { msg_send![counter, name] };
        // Safety: both are NSString objects.
        let equal: bool = unsafe { msg_send![name, isEqualToString: wanted] };
        if equal {
            return true;
        }
    }
    false
}

/// Device queries, never architecture-name assumptions; no GPU allocations or
/// command submissions.
///
/// Upstream counters.zig:59 query.
pub fn query(dev: &Device) -> Capability {
    let mut result = Capability::default();
    if !dev.responds_to("counterSets")
        || !dev.responds_to("newCounterSampleBufferWithDescriptor:error:")
    {
        return result;
    }
    if let Some(set) = timestamp_set(dev) {
        result.timestamp_set = true;
        result.timestamp_counter = has_timestamp(&set);
    }
    result.clock_calibration = dev.responds_to("sampleTimestamps:gpuTimestamp:");
    if dev.responds_to("supportsCounterSampling:") {
        result.stage_boundary = dev
            .0
            .supports_counter_sampling(metal::MTLCounterSamplingPoint::AtStageBoundary);
        result.dispatch_boundary = dev
            .0
            .supports_counter_sampling(metal::MTLCounterSamplingPoint::AtDispatchBoundary);
    }
    result
}

/// Apple's CPU clock samples are nanoseconds; GPU ticks require two-point
/// calibration, not a guessed tick rate.
///
/// Upstream counters.zig:75 sampleClocks.
pub fn sample_clocks(dev: &Device) -> ClockSample {
    let mut result = ClockSample::default();
    dev.0
        .sample_timestamps(&mut result.cpu, &mut result.gpu);
    result
}

/// Upstream counters.zig:80 SampleBuffer.
pub struct SampleBuffer {
    buffer: metal::CounterSampleBuffer,
    count: usize,
}

fn validate_count(count: usize) -> Result<(), CounterError> {
    if count == 0 || count > MAX_SAMPLES {
        return Err(CounterError::InvalidSampleCount);
    }
    Ok(())
}

fn validate_sample_index(count: usize, index: usize) -> Result<(), CounterError> {
    if index >= count {
        return Err(CounterError::CounterSampleIndexOutOfBounds);
    }
    Ok(())
}

fn validate_resolve_count(count: usize, requested: usize) -> Result<(), CounterError> {
    if requested == 0 || requested > count {
        return Err(CounterError::InvalidSampleCount);
    }
    Ok(())
}

impl SampleBuffer {
    /// Shared opaque samples support CPU resolution after command completion,
    /// including stage-only devices.
    ///
    /// Upstream counters.zig:85 init.
    pub fn init(dev: &Device, count: usize) -> Result<SampleBuffer, CounterError> {
        Self::init_impl(Some(dev), count)
    }

    /// `device` is optional so capacity validation can be tested (and is
    /// observable) before any device access, like upstream's `undefined`
    /// device in its walk.
    fn init_impl(
        dev: Option<&Device>,
        count: usize,
    ) -> Result<SampleBuffer, CounterError> {
        validate_count(count)?;
        let dev = dev.ok_or(CounterError::UnsupportedGpuCounters)?;
        let capability = query(dev);
        if capability.mode() == Mode::Unsupported {
            return Err(CounterError::UnsupportedGpuCounters);
        }
        let set = timestamp_set(dev).ok_or(CounterError::CounterSampleBufferCreationFailed)?;
        let descriptor = metal::CounterSampleBufferDescriptor::new();
        descriptor.set_counter_set(&set);
        // Upstream setStorageMode: 0 (MTLStorageModeShared).
        descriptor.set_storage_mode(metal::MTLStorageMode::Shared);
        descriptor.set_sample_count(count as u64);
        let buffer = dev
            .0
            .new_counter_sample_buffer_with_descriptor(&descriptor)
            .map_err(|err| {
                eprintln!("GPU counter sample buffer: {err}");
                CounterError::CounterSampleBufferCreationFailed
            })?;
        Ok(SampleBuffer {
            buffer,
            count,
        })
    }

    fn id(&self) -> Id {
        self.buffer.as_ptr() as Id
    }

    /// Upstream counters.zig:105 sample.
    pub fn sample(&self, encoder: &Encoder<'_>, index: usize) -> Result<(), CounterError> {
        validate_sample_index(self.count, index)?;
        encoder
            .raw()
            .sample_counters_in_buffer(&self.buffer, index as u64, true);
        Ok(())
    }

    /// Caller must ensure GPU completion; borrows a bounded NSData result
    /// without a GPU blit or second copy.
    ///
    /// Upstream counters.zig:111 resolveCompleted.
    pub fn resolve_completed(&self, count: usize) -> Result<Resolved, CounterError> {
        validate_resolve_count(self.count, count)?;
        let range = metal::NSRange {
            location: 0,
            length: count as u64,
        };
        // Safety: a live counter sample buffer; resolveCounterRange returns an
        // autoreleased or nil NSData.
        let data: Id = unsafe { msg_send![self.id(), resolveCounterRange: range] };
        if data.is_null() {
            return Err(CounterError::CounterResolveFailed);
        }
        // Safety: a live NSData.
        let length: usize = unsafe { msg_send![data, length] };
        if length != count * std::mem::size_of::<TimestampResult>() {
            return Err(CounterError::InvalidCounterResultLength);
        }
        // Safety: retain the resolved data so it outlives the autorelease pool,
        // matching upstream's `objc.retain(data)`; released in Drop.
        unsafe {
            let _: Id = msg_send![data, retain];
        }
        Ok(Resolved { data, count })
    }
}

/// Upstream counters.zig:128 Resolved.
pub struct Resolved {
    data: Id,
    count: usize,
}

impl Resolved {
    /// Upstream counters.zig:133 values.
    pub fn values(&self) -> &[TimestampResult] {
        // Safety: a live NSData; bytes is a pointer to at least `count`
        // TimestampResult values (length was checked in resolve_completed).
        let bytes: *const std::os::raw::c_char = unsafe { msg_send![self.data, bytes] };
        debug_assert!(!bytes.is_null());
        // Safety: the pointer is valid for `count` values while `self` owns the
        // NSData and TimestampResult is repr(C) with u64 timestamp.
        unsafe { std::slice::from_raw_parts(bytes.cast::<TimestampResult>(), self.count) }
    }
}

impl Drop for Resolved {
    fn drop(&mut self) {
        // Safety: we own one retained NSData reference.
        unsafe {
            let _: () = msg_send![self.data, release];
        }
    }
}

/// Upstream counters.zig:143 ComputePass.
pub struct ComputePass {
    id: Id,
    attachment: Id,
}

impl ComputePass {
    /// Reusable descriptor; Metal snapshots it when creating an encoder. All
    /// timing encoders are serial.
    ///
    /// Upstream counters.zig:148 init.
    pub fn init() -> Result<ComputePass, CounterError> {
        // Safety: the descriptor class exists on macOS 11+; alloc/init returns
        // an owned descriptor released in Drop.
        unsafe {
            let class = class!(MTLComputePassDescriptor);
            let allocated: Id = msg_send![class, alloc];
            if allocated.is_null() {
                return Err(CounterError::CounterPassCreationFailed);
            }
            let id: Id = msg_send![allocated, init];
            if id.is_null() {
                let _: () = msg_send![allocated, release];
                return Err(CounterError::CounterPassCreationFailed);
            }
            // Upstream @backingInt(types.DispatchType.serial) == 0.
            let _: () = msg_send![id, setDispatchType: 0usize];
            let array: Id = msg_send![id, sampleBufferAttachments];
            if array.is_null() {
                let _: () = msg_send![id, release];
                return Err(CounterError::CounterPassCreationFailed);
            }
            let attachment: Id = msg_send![array, objectAtIndexedSubscript: 0usize];
            Ok(ComputePass { id, attachment })
        }
    }

    /// Upstream counters.zig:156 compute; returns the autoreleased encoder id
    /// (the caller retains it into its owned [`Encoder`]).
    pub fn compute(
        &self,
        cb: &crate::sync::CommandBuffer,
        samples: &SampleBuffer,
        start: usize,
        end: usize,
    ) -> Result<Id, CounterError> {
        if start >= samples.count || end >= samples.count {
            return Err(CounterError::CounterSampleIndexOutOfBounds);
        }
        // Safety: live descriptor attachment, sample buffer and uncommitted
        // command buffer; the returned encoder is autoreleased or nil.
        unsafe {
            let _: () = msg_send![self.attachment, setSampleBuffer: samples.id()];
            let _: () = msg_send![self.attachment, setStartOfEncoderSampleIndex: start];
            let _: () = msg_send![self.attachment, setEndOfEncoderSampleIndex: end];
            let id: Id = msg_send![cb.id(), computeCommandEncoderWithDescriptor: self.id];
            if id.is_null() {
                return Err(CounterError::CounterEncoderCreationFailed);
            }
            Ok(id)
        }
    }
}

impl Drop for ComputePass {
    fn drop(&mut self) {
        // Safety: we own the descriptor from alloc/init.
        unsafe {
            let _: () = msg_send![self.id, release];
        }
    }
}

/// Upstream counters.zig:170 Fence; wraps the existing metal-crate MTLFence
/// wrapper.
pub struct Fence {
    inner: crate::encoder::Fence,
}

impl Fence {
    /// Upstream counters.zig:174 init.
    pub fn init(dev: &Device) -> Result<Fence, CounterError> {
        crate::encoder::Fence::init(dev)
            .map(|inner| Fence { inner })
            .map_err(|_| CounterError::CounterFenceCreationFailed)
    }

    /// Upstream counters.zig:178 update.
    pub fn update(&self, encoder: &Encoder<'_>) {
        self.inner.update(encoder);
    }

    /// Upstream counters.zig:182 updateBlit.
    pub fn update_blit(&self, encoder: &crate::sync::OwnedBlit) {
        // Safety: live fence and blit encoder objects.
        unsafe {
            let _: () =
                msg_send![encoder.encoder_raw(), updateFence: self.inner.id()];
        }
    }

    /// Upstream counters.zig:186 waitCompute.
    pub fn wait_compute(&self, encoder: &Encoder<'_>) {
        self.inner.wait(encoder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream counters.zig test "counter capability prefers dispatch and
    /// refuses missing timestamp data".
    #[test]
    fn counter_capability_prefers_dispatch_and_refuses_missing_timestamp_data() {
        let mut capability = Capability {
            timestamp_set: true,
            timestamp_counter: true,
            clock_calibration: true,
            ..Capability::default()
        };
        assert_eq!(capability.mode(), Mode::Unsupported);
        capability.stage_boundary = true;
        assert_eq!(capability.mode(), Mode::Stage);
        capability.dispatch_boundary = true;
        assert_eq!(capability.mode(), Mode::Dispatch);
        capability.timestamp_counter = false;
        assert_eq!(capability.mode(), Mode::Unsupported);
    }

    /// Upstream counters.zig test "sample buffer capacity rejects invalid
    /// counts before device access".
    #[test]
    fn sample_buffer_capacity_rejects_invalid_counts_before_device_access() {
        assert_eq!(
            SampleBuffer::init_impl(None, 0).err().unwrap(),
            CounterError::InvalidSampleCount
        );
        assert_eq!(
            SampleBuffer::init_impl(None, MAX_SAMPLES + 1)
                .err()
                .unwrap(),
            CounterError::InvalidSampleCount
        );
        assert_eq!(
            validate_sample_index(2, 2).unwrap_err(),
            CounterError::CounterSampleIndexOutOfBounds
        );
        assert_eq!(
            validate_resolve_count(2, 3).unwrap_err(),
            CounterError::InvalidSampleCount
        );
    }
}
