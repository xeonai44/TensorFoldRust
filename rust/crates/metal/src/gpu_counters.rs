//! Same-command-buffer GPU timestamps, bounded resources and no per-span CPU
//! waits.
//!
//! Port of `zig/src/core/gpu_counters.zig` (319 lines). The Zig allocator is
//! Rust's `Vec` (only allocated for an enabled recorder); the opaque Metal
//! handles ride the safe wrappers in [`crate::counters`], and the mutable
//! compute encoder is the metal crate's owned-capable [`Encoder`].

use ::objc::{msg_send, sel, sel_impl};

use crate::counters::{
    self, Capability, ClockSample, ComputePass, CounterError, Fence, Mode, SampleBuffer,
    ERROR_VALUE,
};
use crate::device::Device;
use crate::encoder::Encoder;
use crate::sync::CommandBuffer;

/// Upstream gpu_counters.zig:6 `pub const Class = @import("gpu_profile.zig").Class`.
pub use crate::gpu_profile::Class;
/// Upstream gpu_counters.zig:7 class_count.
pub const CLASS_COUNT: usize = crate::gpu_profile::CLASSES;
/// Upstream gpu_counters.zig:8 max_span_capacity.
pub const MAX_SPAN_CAPACITY: usize = 65536;

/// Upstream gpu_counters.zig:9 Options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub enabled: bool,
    pub max_spans: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            enabled: false,
            max_spans: 512,
        }
    }
}

/// Upstream gpu_counters.zig:10 Span.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub kind: Class,
    pub begin_timestamp: u64,
    pub end_timestamp: u64,
    pub gpu_seconds: f64,
}

impl Default for Span {
    fn default() -> Span {
        Span {
            kind: Class::Dense,
            begin_timestamp: 0,
            end_timestamp: 0,
            gpu_seconds: 0.0,
        }
    }
}

/// Upstream gpu_counters.zig:16 Aggregate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Aggregate {
    pub calls: u64,
    pub gpu_seconds: f64,
}

/// Upstream gpu_counters.zig:17 State.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    Idle,
    Recording,
    Resolved,
    Read,
    Broken,
}

/// The inferred error set of gpu_counters.zig's APIs (including the counters
/// errors it propagates).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecorderError {
    InvalidClockCalibration,
    InvalidCounterSample,
    ReversedCounterSample,
    CounterOutsideCalibration,
    InvalidSpanCapacity,
    UnsupportedGpuCounters,
    CounterRecordingInFlight,
    CounterCommandAlreadySubmitted,
    CounterNotRecording,
    NestedCounterSpan,
    CounterSpanCapacityExceeded,
    CounterEncoderCreationFailed,
    NoActiveCounterSpan,
    UnclosedCounterSpan,
    CounterResultsNotEncoded,
    CounterCommandFailed,
    CounterCommandNotCompleted,
    CounterEncoderStillOpen,
    InvalidSampleCount,
    CounterSampleBufferCreationFailed,
    CounterSampleIndexOutOfBounds,
    CounterResolveFailed,
    InvalidCounterResultLength,
    CounterPassCreationFailed,
    CounterFenceCreationFailed,
}

impl From<CounterError> for RecorderError {
    fn from(err: CounterError) -> RecorderError {
        match err {
            CounterError::InvalidSampleCount => RecorderError::InvalidSampleCount,
            CounterError::UnsupportedGpuCounters => RecorderError::UnsupportedGpuCounters,
            CounterError::CounterSampleBufferCreationFailed => {
                RecorderError::CounterSampleBufferCreationFailed
            }
            CounterError::CounterSampleIndexOutOfBounds => {
                RecorderError::CounterSampleIndexOutOfBounds
            }
            CounterError::CounterResolveFailed => RecorderError::CounterResolveFailed,
            CounterError::InvalidCounterResultLength => {
                RecorderError::InvalidCounterResultLength
            }
            CounterError::CounterPassCreationFailed => RecorderError::CounterPassCreationFailed,
            CounterError::CounterEncoderCreationFailed => {
                RecorderError::CounterEncoderCreationFailed
            }
            CounterError::CounterFenceCreationFailed => RecorderError::CounterFenceCreationFailed,
        }
    }
}

impl std::fmt::Display for RecorderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RecorderError::InvalidClockCalibration => "InvalidClockCalibration",
            RecorderError::InvalidCounterSample => "InvalidCounterSample",
            RecorderError::ReversedCounterSample => "ReversedCounterSample",
            RecorderError::CounterOutsideCalibration => "CounterOutsideCalibration",
            RecorderError::InvalidSpanCapacity => "InvalidSpanCapacity",
            RecorderError::UnsupportedGpuCounters => "UnsupportedGpuCounters",
            RecorderError::CounterRecordingInFlight => "CounterRecordingInFlight",
            RecorderError::CounterCommandAlreadySubmitted => "CounterCommandAlreadySubmitted",
            RecorderError::CounterNotRecording => "CounterNotRecording",
            RecorderError::NestedCounterSpan => "NestedCounterSpan",
            RecorderError::CounterSpanCapacityExceeded => "CounterSpanCapacityExceeded",
            RecorderError::CounterEncoderCreationFailed => "CounterEncoderCreationFailed",
            RecorderError::NoActiveCounterSpan => "NoActiveCounterSpan",
            RecorderError::UnclosedCounterSpan => "UnclosedCounterSpan",
            RecorderError::CounterResultsNotEncoded => "CounterResultsNotEncoded",
            RecorderError::CounterCommandFailed => "CounterCommandFailed",
            RecorderError::CounterCommandNotCompleted => "CounterCommandNotCompleted",
            RecorderError::CounterEncoderStillOpen => "CounterEncoderStillOpen",
            RecorderError::InvalidSampleCount => "InvalidSampleCount",
            RecorderError::CounterSampleBufferCreationFailed => {
                "CounterSampleBufferCreationFailed"
            }
            RecorderError::CounterSampleIndexOutOfBounds => "CounterSampleIndexOutOfBounds",
            RecorderError::CounterResolveFailed => "CounterResolveFailed",
            RecorderError::InvalidCounterResultLength => "InvalidCounterResultLength",
            RecorderError::CounterPassCreationFailed => "CounterPassCreationFailed",
            RecorderError::CounterFenceCreationFailed => "CounterFenceCreationFailed",
        })
    }
}

impl std::error::Error for RecorderError {}

/// Two reference samples convert GPU ticks to nanoseconds; never use CPU span
/// time.
///
/// Upstream gpu_counters.zig:20 Calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Calibration {
    pub before: ClockSample,
    pub after: ClockSample,
}

impl Calibration {
    /// Upstream gpu_counters.zig:24 secondsPerTick.
    pub fn seconds_per_tick(&self) -> Result<f64, RecorderError> {
        if self.after.cpu <= self.before.cpu || self.after.gpu <= self.before.gpu {
            return Err(RecorderError::InvalidClockCalibration);
        }
        let cpu_delta = (self.after.cpu - self.before.cpu) as f64;
        let gpu_delta = (self.after.gpu - self.before.gpu) as f64;
        Ok(cpu_delta / gpu_delta * 1e-9)
    }

    /// Upstream gpu_counters.zig:31 duration.
    pub fn duration(&self, begin: u64, end: u64) -> Result<f64, RecorderError> {
        if begin == 0 || end == 0 || begin == ERROR_VALUE || end == ERROR_VALUE {
            return Err(RecorderError::InvalidCounterSample);
        }
        if end < begin {
            return Err(RecorderError::ReversedCounterSample);
        }
        if begin < self.before.gpu || end > self.after.gpu {
            return Err(RecorderError::CounterOutsideCalibration);
        }
        let ticks = (end - begin) as f64;
        Ok(ticks * self.seconds_per_tick()?)
    }
}

/// Upstream gpu_counters.zig:40 Resources. Fields are declared in release
/// order (pass, fence, samples, device), matching upstream deinit.
struct Resources {
    pass: Option<ComputePass>,
    fence: Fence,
    samples: SampleBuffer,
    device: Device,
}

impl Resources {
    /// Upstream gpu_counters.zig:46 init.
    fn init(
        device: &Device,
        mode: Mode,
        sample_count: usize,
    ) -> Result<Resources, CounterError> {
        let samples = SampleBuffer::init(device, sample_count)?;
        let fence = Fence::init(device)?;
        let pass = if mode == Mode::Stage {
            Some(ComputePass::init()?)
        } else {
            None
        };
        Ok(Resources {
            pass,
            fence,
            samples,
            device: device.clone(),
        })
    }
}

/// Upstream gpu_counters.zig:68 Recorder.
pub struct Recorder {
    resources: Option<Resources>,
    hardware: Capability,
    spans: Vec<Span>,
    max_spans: usize,
    active_span: Option<usize>,
    command_buffer: Option<CommandBuffer>,
    encoder_open: bool,
    state: State,
    clock_before: ClockSample,
    /// Upstream public field `calibration` (read by metal_counter_consumer).
    pub calibration: Option<Calibration>,
    totals: [Aggregate; CLASS_COUNT],
}

impl Default for Recorder {
    fn default() -> Recorder {
        Recorder {
            resources: None,
            hardware: Capability::default(),
            spans: Vec::new(),
            max_spans: 0,
            active_span: None,
            command_buffer: None,
            encoder_open: false,
            state: State::Idle,
            clock_before: ClockSample::default(),
            calibration: None,
            totals: [Aggregate::default(); CLASS_COUNT],
        }
    }
}

impl Recorder {
    /// Init-only bounded storage; disabled init allocates nothing.
    ///
    /// Upstream gpu_counters.zig:83 init (allocator omitted in Rust).
    pub fn init(device: &Device, options: Options) -> Result<Recorder, RecorderError> {
        Self::init_impl(Some(device), options)
    }

    /// `device` is optional so the pure walks can prove capacity validation
    /// happens before any device access (upstream passes `undefined`).
    fn init_impl(
        device: Option<&Device>,
        options: Options,
    ) -> Result<Recorder, RecorderError> {
        let mut self_ = Recorder::default();
        if !options.enabled {
            return Ok(self_);
        }
        if options.max_spans == 0 || options.max_spans > MAX_SPAN_CAPACITY {
            return Err(RecorderError::InvalidSpanCapacity);
        }
        let device = device.ok_or(RecorderError::UnsupportedGpuCounters)?;
        self_.hardware = counters::query(device);
        let mode = self_.hardware.mode();
        if mode == Mode::Unsupported {
            return Err(RecorderError::UnsupportedGpuCounters);
        }
        self_.spans = Vec::with_capacity(options.max_spans);
        self_.max_spans = options.max_spans;
        self_.resources = Some(Resources::init(device, mode, options.max_spans * 2)?);
        Ok(self_)
    }

    /// Upstream gpu_counters.zig:96 enabled.
    pub fn enabled(&self) -> bool {
        self.resources.is_some()
    }

    /// For disabled Recorders this is intentionally unqueried; use
    /// `counters::query(device)` to inspect hardware.
    ///
    /// Upstream gpu_counters.zig:101 capability.
    pub fn capability(&self) -> Capability {
        self.hardware
    }

    /// Bind the caller's uncommitted command buffer with an open compute
    /// encoder; do not commit inside this API.
    ///
    /// Upstream gpu_counters.zig:106 beginCommand.
    pub fn begin_command(&mut self, cb: &CommandBuffer) -> Result<(), RecorderError> {
        if !self.enabled() {
            self.encoder_open = true;
            return Ok(());
        }
        if self.state != State::Idle && self.state != State::Read {
            return Err(RecorderError::CounterRecordingInFlight);
        }
        if cb.status() != ::metal::MTLCommandBufferStatus::NotEnqueued {
            return Err(RecorderError::CounterCommandAlreadySubmitted);
        }
        self.command_buffer = Some(cb.clone());
        self.clock_before = counters::sample_clocks(
            &self
                .resources
                .as_ref()
                .expect("enabled recorder owns resources")
                .device,
        );
        self.calibration = None;
        self.spans.clear();
        self.active_span = None;
        self.totals = [Aggregate::default(); CLASS_COUNT];
        self.encoder_open = true;
        self.state = State::Recording;
        Ok(())
    }

    /// Non-nested spans; stage mode rotates fenced encoders, requiring
    /// resource and pipeline rebinding.
    ///
    /// Upstream gpu_counters.zig:124 beginSpan.
    pub fn begin_span(
        &mut self,
        encoder: &mut Encoder<'_>,
        kind: Class,
    ) -> Result<(), RecorderError> {
        if !self.enabled() {
            return Ok(());
        }
        if self.state != State::Recording || !self.encoder_open {
            return Err(RecorderError::CounterNotRecording);
        }
        if self.active_span.is_some() {
            return Err(RecorderError::NestedCounterSpan);
        }
        if self.spans.len() == self.max_spans {
            return Err(RecorderError::CounterSpanCapacityExceeded);
        }
        let index = self.spans.len();
        if self.hardware.mode() == Mode::Dispatch {
            let resources = self
                .resources
                .as_ref()
                .expect("enabled recorder owns resources");
            resources.samples.sample(encoder, index * 2)?;
        } else {
            let resources = self
                .resources
                .as_ref()
                .expect("enabled recorder owns resources");
            resources.fence.update(encoder);
            encoder.end();
            self.encoder_open = false;
            let id = {
                let cb = self
                    .command_buffer
                    .as_ref()
                    .expect("recording recorder owns a command buffer");
                resources
                    .pass
                    .as_ref()
                    .expect("stage mode owns a compute pass")
                    .compute(cb, &resources.samples, index * 2, index * 2 + 1)
            };
            let id = match id {
                Ok(id) => id,
                Err(err) => {
                    self.state = State::Broken;
                    return Err(err.into());
                }
            };
            encoder.replace(id);
            self.encoder_open = true;
            resources.fence.wait_compute(encoder);
        }
        self.spans.push(Span {
            kind,
            ..Span::default()
        });
        self.active_span = Some(index);
        Ok(())
    }

    /// On stage-only devices the returned uninstrumented encoder still waits
    /// for all writes of the previous span.
    ///
    /// Upstream gpu_counters.zig:150 endSpan.
    pub fn end_span(&mut self, encoder: &mut Encoder<'_>) -> Result<(), RecorderError> {
        if !self.enabled() {
            return Ok(());
        }
        if self.state != State::Recording || !self.encoder_open {
            return Err(RecorderError::CounterNotRecording);
        }
        let index = self
            .active_span
            .ok_or(RecorderError::NoActiveCounterSpan)?;
        if self.hardware.mode() == Mode::Dispatch {
            let resources = self
                .resources
                .as_ref()
                .expect("enabled recorder owns resources");
            resources.samples.sample(encoder, index * 2 + 1)?;
        } else {
            let resources = self
                .resources
                .as_ref()
                .expect("enabled recorder owns resources");
            resources.fence.update(encoder);
            encoder.end();
            self.encoder_open = false;
            let id = {
                let cb = self
                    .command_buffer
                    .as_ref()
                    .expect("recording recorder owns a command buffer");
                // Safety: live uncommitted command buffer; a serial compute
                // encoder is autoreleased or nil.
                let id: crate::objc::Id = unsafe {
                    msg_send![cb.id(), computeCommandEncoderWithDispatchType: 0usize]
                };
                if id.is_null() {
                    None
                } else {
                    Some(id)
                }
            };
            let id = match id {
                Some(id) => id,
                None => {
                    self.state = State::Broken;
                    return Err(RecorderError::CounterEncoderCreationFailed);
                }
            };
            encoder.replace(id);
            self.encoder_open = true;
            resources.fence.wait_compute(encoder);
        }
        self.active_span = None;
        Ok(())
    }

    /// Ends the final encoder before the caller's existing commit/wait;
    /// resolution requires completion.
    ///
    /// Upstream gpu_counters.zig:176 finishEncoding.
    pub fn finish_encoding(&mut self, encoder: &Encoder<'_>) -> Result<(), RecorderError> {
        if !self.enabled() {
            encoder.end();
            self.encoder_open = false;
            return Ok(());
        }
        if self.state != State::Recording || !self.encoder_open {
            return Err(RecorderError::CounterNotRecording);
        }
        if self.active_span.is_some() {
            return Err(RecorderError::UnclosedCounterSpan);
        }
        encoder.end();
        self.encoder_open = false;
        self.state = State::Resolved;
        Ok(())
    }

    /// Cancels unsubmitted work, closing any surviving encoder, including
    /// after encoder creation failure.
    ///
    /// Upstream gpu_counters.zig:190 cancelEncoding.
    pub fn cancel_encoding(&mut self, encoder: &Encoder<'_>) -> Result<(), RecorderError> {
        if let Some(cb) = &self.command_buffer
            && cb.status() != ::metal::MTLCommandBufferStatus::NotEnqueued
        {
            return Err(RecorderError::CounterCommandAlreadySubmitted);
        }
        if self.encoder_open {
            encoder.end();
            self.encoder_open = false;
        }
        self.discard_after_completion()
    }

    /// No wait or fallback; results are borrowed until beginCommand,
    /// discardAfterCompletion or deinit.
    ///
    /// Upstream gpu_counters.zig:202 readAfterCompletion.
    pub fn read_after_completion(&mut self) -> Result<&[Span], RecorderError> {
        if !self.enabled() {
            return Ok(&[]);
        }
        if self.state == State::Read {
            return Ok(&self.spans);
        }
        if self.state != State::Resolved {
            return Err(RecorderError::CounterResultsNotEncoded);
        }
        let status = self
            .command_buffer
            .as_ref()
            .expect("resolved recorder owns a command buffer")
            .status();
        if status == ::metal::MTLCommandBufferStatus::Error {
            return Err(RecorderError::CounterCommandFailed);
        }
        if status != ::metal::MTLCommandBufferStatus::Completed {
            return Err(RecorderError::CounterCommandNotCompleted);
        }
        let calibration = Calibration {
            before: self.clock_before,
            after: counters::sample_clocks(
                &self
                    .resources
                    .as_ref()
                    .expect("enabled recorder owns resources")
                    .device,
            ),
        };
        if self.spans.is_empty() {
            self.command_buffer = None;
            self.state = State::Read;
            return Ok(&[]);
        }
        let span_count = self.spans.len();
        let resolved = self
            .resources
            .as_ref()
            .expect("enabled recorder owns resources")
            .samples
            .resolve_completed(span_count * 2)?;
        let results = resolved.values();
        // Validate every sample before publishing partial totals; retrying
        // cannot duplicate accumulated calls.
        for i in 0..span_count {
            let begin = results[i * 2].timestamp;
            let end = results[i * 2 + 1].timestamp;
            calibration.duration(begin, end)?;
        }
        for i in 0..span_count {
            let begin = results[i * 2].timestamp;
            let end = results[i * 2 + 1].timestamp;
            let span = &mut self.spans[i];
            span.begin_timestamp = begin;
            span.end_timestamp = end;
            span.gpu_seconds = calibration.duration(begin, end)?;
            let aggregate = &mut self.totals[span.kind.index()];
            aggregate.calls += 1;
            aggregate.gpu_seconds += span.gpu_seconds;
        }
        self.calibration = Some(calibration);
        self.command_buffer = None;
        self.state = State::Read;
        Ok(&self.spans)
    }

    /// Upstream gpu_counters.zig:243 aggregates.
    pub fn aggregates(&self) -> [Aggregate; CLASS_COUNT] {
        self.totals
    }

    /// Discards closed, unsubmitted or completed recordings; in-flight
    /// resources are never reused.
    ///
    /// Upstream gpu_counters.zig:248 discardAfterCompletion.
    pub fn discard_after_completion(&mut self) -> Result<(), RecorderError> {
        if self.encoder_open {
            return Err(RecorderError::CounterEncoderStillOpen);
        }
        if let Some(cb) = &self.command_buffer {
            match cb.status() {
                ::metal::MTLCommandBufferStatus::NotEnqueued
                | ::metal::MTLCommandBufferStatus::Completed
                | ::metal::MTLCommandBufferStatus::Error => {}
                _ => return Err(RecorderError::CounterCommandNotCompleted),
            }
            self.command_buffer = None;
        }
        self.state = State::Idle;
        self.spans.clear();
        self.active_span = None;
        self.totals = [Aggregate::default(); CLASS_COUNT];
        self.calibration = None;
        Ok(())
    }

    /// Unique ownership: do not copy; cancel unsubmitted work or await
    /// completion before destruction.
    ///
    /// Upstream gpu_counters.zig:266 deinit.
    pub fn deinit(&mut self) -> Result<(), RecorderError> {
        self.discard_after_completion()?;
        if self.resources.take().is_some() {
            self.spans = Vec::new();
        }
        self.hardware = Capability::default();
        self.max_spans = 0;
        self.active_span = None;
        self.command_buffer = None;
        self.encoder_open = false;
        self.state = State::Idle;
        self.clock_before = ClockSample::default();
        self.calibration = None;
        self.totals = [Aggregate::default(); CLASS_COUNT];
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counters::{ClockSample, ERROR_VALUE};

    /// Upstream gpu_counters.zig:276 test "calibration converts GPU ticks
    /// rather than CPU span time".
    #[test]
    fn calibration_converts_gpu_ticks_rather_than_cpu_span_time() {
        let calibration = Calibration {
            before: ClockSample {
                cpu: 1000,
                gpu: 100,
            },
            after: ClockSample {
                cpu: 5000,
                gpu: 300,
            },
        };
        assert!((calibration.duration(150, 200).unwrap() - 1e-6).abs() < 1e-15);
        assert!((calibration.duration(175, 175).unwrap() - 0.0).abs() < 1e-15);
        assert_eq!(
            calibration.duration(ERROR_VALUE, 200),
            Err(RecorderError::InvalidCounterSample)
        );
        assert_eq!(
            calibration.duration(200, 150),
            Err(RecorderError::ReversedCounterSample)
        );
        assert_eq!(
            calibration.duration(99, 200),
            Err(RecorderError::CounterOutsideCalibration)
        );
        let invalid = Calibration {
            before: ClockSample {
                cpu: 1000,
                gpu: 100,
            },
            after: ClockSample {
                cpu: 1000,
                gpu: 300,
            },
        };
        assert_eq!(
            invalid.seconds_per_tick(),
            Err(RecorderError::InvalidClockCalibration)
        );
    }

    /// Upstream gpu_counters.zig:287 test "disabled recorder allocates nothing
    /// and never touches a device or encoder for spans".
    #[test]
    fn disabled_recorder_allocates_nothing_and_never_touches_a_device_or_encoder_for_spans() {
        let mut recorder = Recorder::init_impl(None, Options::default()).unwrap();
        let mut encoder = Encoder::detached();
        recorder
            .begin_span(&mut encoder, Class::Attention)
            .unwrap();
        recorder.end_span(&mut encoder).unwrap();
        assert!(!recorder.enabled());
        assert_eq!(recorder.read_after_completion().unwrap().len(), 0);
        for aggregate in recorder.aggregates() {
            assert_eq!(aggregate.calls, 0);
        }
        recorder.deinit().unwrap();
    }

    /// Upstream gpu_counters.zig:298 test "calibration rejects missing samples,
    /// both reversed clocks and both range boundaries".
    #[test]
    fn calibration_rejects_missing_samples_both_reversed_clocks_and_both_range_boundaries() {
        let c = Calibration {
            before: ClockSample {
                cpu: 1000,
                gpu: 100,
            },
            after: ClockSample {
                cpu: 5000,
                gpu: 300,
            },
        };
        assert_eq!(
            c.duration(0, 200),
            Err(RecorderError::InvalidCounterSample)
        );
        assert_eq!(
            c.duration(100, ERROR_VALUE),
            Err(RecorderError::InvalidCounterSample)
        );
        assert_eq!(
            c.duration(150, 301),
            Err(RecorderError::CounterOutsideCalibration)
        );
        assert!((c.duration(100, 300).unwrap() - 4e-6).abs() < 1e-15);
        let bad_gpu = Calibration {
            before: c.before,
            after: ClockSample {
                cpu: 5000,
                gpu: 99,
            },
        };
        let bad_cpu = Calibration {
            before: c.before,
            after: ClockSample {
                cpu: 999,
                gpu: 300,
            },
        };
        assert_eq!(
            bad_gpu.seconds_per_tick(),
            Err(RecorderError::InvalidClockCalibration)
        );
        assert_eq!(
            bad_cpu.seconds_per_tick(),
            Err(RecorderError::InvalidClockCalibration)
        );
    }

    /// Upstream gpu_counters.zig:310 test "enabled capacity validation occurs
    /// before any device access".
    #[test]
    fn enabled_capacity_validation_occurs_before_any_device_access() {
        assert_eq!(
            Recorder::init_impl(
                None,
                Options {
                    enabled: true,
                    max_spans: 0,
                }
            )
            .err()
            .unwrap(),
            RecorderError::InvalidSpanCapacity
        );
        assert_eq!(
            Recorder::init_impl(
                None,
                Options {
                    enabled: true,
                    max_spans: MAX_SPAN_CAPACITY + 1,
                }
            )
            .err()
            .unwrap(),
            RecorderError::InvalidSpanCapacity
        );
    }

    /// Hardware walk (upstream metal_counter_consumer.zig exercises the same
    /// shape): records one real dispatch through the counter sample buffer and
    /// skips cleanly when the device or build lacks Metal counters.
    #[test]
    fn hardware_recorder_round_trip_when_supported() {
        use crate::device::Gpu;
        use crate::sync::OwnedPass;
        use crate::{Kernels, kernels_builtin};

        if !kernels_builtin() {
            eprintln!("skipping: no Metal toolchain in this build");
            return;
        }
        let Some(gpu) = Gpu::open() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let capability = counters::query(gpu.device());
        if capability.mode() == Mode::Unsupported {
            eprintln!("skipping: GPU counters unsupported ({capability:?})");
            return;
        }
        let kernels = Kernels::from_builtin(gpu.device()).expect("builtin metallib");
        let vadd = kernels.pipeline(gpu.device(), "tf_vadd").expect("tf_vadd");
        let n = 64u32;
        let a: Vec<u8> = (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let b: Vec<u8> = (0..n).flat_map(|i| (2.0 * i as f32).to_le_bytes()).collect();
        let n_bytes = gpu.buffer_with_data(&n.to_le_bytes());
        let ba = gpu.buffer_with_data(&a);
        let bb = gpu.buffer_with_data(&b);
        let out = gpu.buffer_with_len(n as usize * 4);

        let mut recorder = Recorder::init(
            gpu.device(),
            Options {
                enabled: true,
                max_spans: 1,
            },
        )
        .expect("counter recorder");
        let cb = CommandBuffer::from_queue(&gpu.queue());
        recorder.begin_command(&cb).expect("begin command");
        {
            let pass = OwnedPass::compute(cb.clone());
            let mut encoder = pass.encoder();
            recorder.begin_span(&mut encoder, Class::Dense).expect("begin span");
            encoder.set_pipeline(&vadd);
            encoder.set_buffer(&ba, 0, 0);
            encoder.set_buffer(&bb, 0, 1);
            encoder.set_buffer(&out, 0, 2);
            encoder.set_buffer(&n_bytes, 0, 3);
            encoder.dispatch((n as u64, 1, 1), (64, 1, 1));
            recorder.end_span(&mut encoder).expect("end span");
            recorder
                .finish_encoding(&encoder)
                .expect("finish encoding");
        }
        cb.commit();
        cb.wait();
        assert!(cb.failure().is_none());
        let spans = recorder.read_after_completion().expect("read spans");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].kind, Class::Dense);
        assert!(spans[0].gpu_seconds >= 0.0);
        assert_eq!(recorder.aggregates()[Class::Dense.index()].calls, 1);
        recorder.deinit().expect("deinit");
    }
}
