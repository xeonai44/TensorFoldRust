//! Model-free dependent FP32 operators with untracked resources and one
//! externally completed command buffer.
//!
//! Port of `zig/src/metal_counter_consumer.zig` and its GPU walks. The
//! allocator arguments are dropped (the port's recorder owns its `Vec`).

#![cfg(target_os = "macos")]

use crate::device::{Buffer, Device};
use crate::gpu_counters::{
    Aggregate, Calibration, Class, Options, Recorder, RecorderError, Span, CLASS_COUNT,
};
use crate::library::Library;
use crate::pipeline::Pipeline;
use crate::sync::{CommandBuffer, OwnedPass, SharedEvent};
use crate::Queue;

/// Upstream `metal_counter_consumer.zig:5  source`.
const SOURCE: &str = include_str!("../../../kernels/metal/core/counter_probe.metal");
/// Upstream: `metal_counter_consumer.zig:6  element_count`.
pub const ELEMENT_COUNT: u32 = 4096;
pub const CLASSES: [Class; 3] = [Class::Dense, Class::Activation, Class::Copy];

/// Upstream `metal_counter_consumer.zig:10  Report`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub spans: [Span; 3],
    pub aggregates: [Aggregate; CLASS_COUNT],
    pub calibration: Calibration,
    pub in_flight_rejected: bool,
}

/// Why a probe refused (upstream's inferred error set names).
#[derive(Clone, Debug, PartialEq)]
pub enum ConsumerError {
    CounterConsumerGpuFailure,
    CounterConsumerOutputMismatch,
    CounterConsumerInstrumentationChangedBits,
    CounterConsumerSpanCountMismatch,
    CounterConsumerClassMismatch,
    MissingClockCalibration,
    InvalidCounterSample,
    CounterExpectedFailureMissing,
    Recorder(RecorderError),
}

impl From<RecorderError> for ConsumerError {
    fn from(err: RecorderError) -> ConsumerError {
        ConsumerError::Recorder(err)
    }
}

impl std::fmt::Display for ConsumerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConsumerError::CounterConsumerGpuFailure => f.write_str("CounterConsumerGpuFailure"),
            ConsumerError::CounterConsumerOutputMismatch => {
                f.write_str("CounterConsumerOutputMismatch")
            }
            ConsumerError::CounterConsumerInstrumentationChangedBits => {
                f.write_str("CounterConsumerInstrumentationChangedBits")
            }
            ConsumerError::CounterConsumerSpanCountMismatch => {
                f.write_str("CounterConsumerSpanCountMismatch")
            }
            ConsumerError::CounterConsumerClassMismatch => {
                f.write_str("CounterConsumerClassMismatch")
            }
            ConsumerError::MissingClockCalibration => f.write_str("MissingClockCalibration"),
            ConsumerError::InvalidCounterSample => f.write_str("InvalidCounterSample"),
            ConsumerError::CounterExpectedFailureMissing => {
                f.write_str("CounterExpectedFailureMissing")
            }
            ConsumerError::Recorder(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ConsumerError {}

/// Upstream `metal_counter_consumer.zig:17  Consumer`.
pub struct Consumer {
    device: Device,
    queue: Queue,
    pipeline: Pipeline,
    a: Buffer,
    b: Buffer,
    indirect: Buffer,
    gate: SharedEvent,
    next_gate: u64,
}

fn initial(index: usize) -> f32 {
    ((index % 127) as i32 - 63) as f32
}

fn write_f32s(buffer: &mut Buffer, values: impl Iterator<Item = f32>) {
    let bytes = buffer.bytes_mut();
    for (chunk, value) in bytes.chunks_exact_mut(4).zip(values) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
}

fn read_f32(buffer: &Buffer, index: usize) -> f32 {
    let at = index * 4;
    f32::from_ne_bytes(buffer.bytes()[at..at + 4].try_into().expect("four bytes"))
}

impl Consumer {
    /// Upstream `metal_counter_consumer.zig:26  init`.
    pub fn init(device: &Device) -> Result<Consumer, ConsumerError> {
        let queue = device.new_queue();
        let library = Library::from_source(device, SOURCE, crate::library::CompileOptions::mlx())
            .map_err(|_| ConsumerError::CounterConsumerGpuFailure)?;
        let pipeline = library
            .pipeline(device, "tf_counter_affine", false)
            .map_err(|_| ConsumerError::CounterConsumerGpuFailure)?;
        let options = tensorfold_metal_options();
        let a = device.buffer_with_options(ELEMENT_COUNT as usize * 4, options);
        let b = device.buffer_with_options(ELEMENT_COUNT as usize * 4, options);
        let mut indirect = device.buffer_with_options(3 * 4, options);
        {
            let bytes = indirect.bytes_mut();
            let counts = [ELEMENT_COUNT / 256, 1, 1];
            for (chunk, value) in bytes
                .chunks_exact_mut(4)
                .zip(counts.iter().copied())
            {
                chunk.copy_from_slice(&value.to_ne_bytes());
            }
        }
        let gate = device
            .shared_event()
            .map_err(|_| ConsumerError::CounterConsumerGpuFailure)?;
        Ok(Consumer {
            device: device.clone(),
            queue,
            pipeline,
            a,
            b,
            indirect,
            gate,
            next_gate: 1,
        })
    }

    // Upstream `deinit` is the owned drop of the event, buffers, pipeline,
    // queue and device clone.

    /// The only CPU wait is the consumer's original final completion wait,
    /// never a span wait.
    ///
    /// Upstream: `metal_counter_consumer.zig:64  execute`.
    pub fn execute(&mut self, recorder: &mut Recorder) -> Result<(), ConsumerError> {
        write_f32s(&mut self.a, (0..ELEMENT_COUNT as usize).map(initial));
        write_f32s(
            &mut self.b,
            (0..ELEMENT_COUNT as usize).map(|_| f32::NAN),
        );
        let cb = CommandBuffer::from_queue(&self.queue);
        let gate_value = self.next_gate;
        self.next_gate += 1;
        cb.wait_for(&self.gate, gate_value);
        recorder.begin_command(&cb)?;
        let pass = OwnedPass::compute(cb.clone());
        let mut encoder = pass.encoder();
        let mut submitted = false;
        let result: Result<(), ConsumerError> = (|| {
            let scales = [2.0f32, 1.0, 0.5];
            let biases = [1.0f32, -3.0, 2.0];
            for (i, kind) in CLASSES.iter().copied().enumerate() {
                recorder.begin_span(&mut encoder, kind)?;
                let (input, output) = if i % 2 == 0 {
                    (&self.a, &self.b)
                } else {
                    (&self.b, &self.a)
                };
                encoder.set_pipeline(&self.pipeline);
                encoder.set_buffer(input, 0, 0);
                encoder.set_buffer(output, 0, 1);
                encoder.set_value(&ELEMENT_COUNT, 2);
                encoder.set_value(&scales[i], 3);
                encoder.set_value(&biases[i], 4);
                encoder.use_resource(input, 1);
                encoder.use_resource(output, 2);
                encoder.use_resource(&self.indirect, 1);
                if i == 1 {
                    encoder.dispatch_indirect(&self.indirect, 0, [256, 1, 1]);
                } else {
                    encoder.dispatch(
                        (ELEMENT_COUNT as u64, 1, 1),
                        (256, 1, 1),
                    );
                }
                encoder.barrier();
                recorder.end_span(&mut encoder)?;
            }
            recorder.finish_encoding(&encoder)?;
            cb.commit();
            submitted = true;
            if recorder.enabled() {
                expect_failure(
                    RecorderError::CounterCommandNotCompleted,
                    recorder.read_after_completion().map(|_| ()),
                )?;
                expect_failure(
                    RecorderError::CounterRecordingInFlight,
                    recorder.begin_command(&cb),
                )?;
                expect_failure(
                    RecorderError::CounterCommandNotCompleted,
                    recorder.discard_after_completion(),
                )?;
                expect_failure(
                    RecorderError::CounterCommandNotCompleted,
                    recorder.deinit(),
                )?;
            }
            self.gate.set(gate_value);
            cb.wait();
            if cb.failure().is_some() {
                return Err(ConsumerError::CounterConsumerGpuFailure);
            }
            let _ = recorder.read_after_completion()?;
            for i in 0..ELEMENT_COUNT as usize {
                let value = read_f32(&self.b, i);
                let expected = initial((i + 3) % ELEMENT_COUNT as usize) + 1.0;
                if value.to_bits() != expected.to_bits() {
                    return Err(ConsumerError::CounterConsumerOutputMismatch);
                }
            }
            Ok(())
        })();
        if let Err(err) = result {
            if submitted {
                self.gate.set(gate_value);
                cb.wait();
                let _ = recorder.discard_after_completion();
            } else {
                let _ = recorder.cancel_encoding(&encoder);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Upstream: `metal_counter_consumer.zig:121  probe`.
    pub fn probe(&mut self) -> Result<Report, ConsumerError> {
        let mut plain = Recorder::init(&self.device, Options::default())?;
        self.execute(&mut plain)?;
        let _ = plain.deinit();
        let expected_bits: Vec<u32> = (0..ELEMENT_COUNT as usize)
            .map(|i| read_f32(&self.b, i).to_bits())
            .collect();
        let mut instrumented = Recorder::init(
            &self.device,
            Options {
                enabled: true,
                max_spans: 3,
            },
        )?;
        self.execute(&mut instrumented)?;
        for (i, want) in expected_bits.iter().enumerate() {
            if read_f32(&self.b, i).to_bits() != *want {
                return Err(ConsumerError::CounterConsumerInstrumentationChangedBits);
            }
        }
        let spans_vec = instrumented.read_after_completion()?.to_vec();
        if spans_vec.len() != 3 {
            return Err(ConsumerError::CounterConsumerSpanCountMismatch);
        }
        let aggregates = instrumented.aggregates();
        let calibration = instrumented
            .calibration
            .ok_or(ConsumerError::MissingClockCalibration)?;
        let spans: [Span; 3] = [
            spans_vec[0],
            spans_vec[1],
            spans_vec[2],
        ];
        let mut seconds: f64 = 0.0;
        for (span, kind) in spans.iter().zip(CLASSES.iter().copied()) {
            if span.kind != kind {
                return Err(ConsumerError::CounterConsumerClassMismatch);
            }
            seconds += span.gpu_seconds;
        }
        if seconds <= 0.0 || !seconds.is_finite() {
            return Err(ConsumerError::InvalidCounterSample);
        }
        Ok(Report {
            spans,
            aggregates,
            calibration,
            in_flight_rejected: true,
        })
    }
}

fn tensorfold_metal_options() -> ::metal::MTLResourceOptions {
    ::metal::MTLResourceOptions::StorageModeShared
        | ::metal::MTLResourceOptions::HazardTrackingModeUntracked
}

fn expect_failure(
    expected: RecorderError,
    result: Result<(), RecorderError>,
) -> Result<(), ConsumerError> {
    match result {
        Ok(()) => Err(ConsumerError::CounterExpectedFailureMissing),
        Err(err) if err == expected => Ok(()),
        Err(err) => Err(ConsumerError::Recorder(err)),
    }
}

/// Upstream: `metal_counter_consumer.zig:160  supportedDevice`.
#[cfg(test)]
fn supported_device() -> Option<Device> {
    use crate::counters;
    let gpu = crate::device::Gpu::open()?;
    let device = gpu.device().clone();
    if counters::query(&device).mode() == counters::Mode::Unsupported {
        return None;
    }
    Some(device)
}

/// Upstream: `metal_counter_consumer.zig:175  test "sampled dependent direct
/// and indirect operators preserve FP32 bits and repeat without stale
/// samples"`.
#[test]
fn sampled_dependent_direct_and_indirect_operators_preserve_fp32_bits_and_repeat_without_stale_samples() {
    let Some(device) = supported_device() else {
        return;
    };
    let mut consumer = Consumer::init(&device).expect("the counter consumer compiles");
    let first = consumer.probe().expect("the first probe");
    let second = consumer.probe().expect("the second probe");
    for ((a, b), kind) in first
        .spans
        .iter()
        .zip(second.spans.iter())
        .zip(CLASSES.iter().copied())
    {
        assert_eq!(kind, a.kind);
        assert_eq!(kind, b.kind);
        assert!(b.begin_timestamp >= a.end_timestamp);
        assert_eq!(
            1,
            second.aggregates[kind.index()].calls
        );
    }
    assert!(first.in_flight_rejected && second.in_flight_rejected);
}

/// Upstream: `metal_counter_consumer.zig:191  test "bounded recorder rejects
/// nesting, overflow, open spans and premature reuse then cancels and reuses"`.
#[test]
fn bounded_recorder_rejects_nesting_overflow_open_spans_and_premature_reuse_then_cancels_and_reuses() {
    let Some(device) = supported_device() else {
        return;
    };
    let queue = device.new_queue();
    let mut recorder = Recorder::init(
        &device,
        Options {
            enabled: true,
            max_spans: 1,
        },
    )
    .expect("the recorder");
    let cb = CommandBuffer::from_queue(&queue);
    recorder.begin_command(&cb).expect("begin");
    let pass = OwnedPass::compute(cb.clone());
    let mut encoder = pass.encoder();
    assert_eq!(
        recorder.deinit(),
        Err(RecorderError::CounterEncoderStillOpen)
    );
    assert_eq!(
        recorder.discard_after_completion(),
        Err(RecorderError::CounterEncoderStillOpen)
    );
    assert_eq!(
        recorder.begin_command(&cb),
        Err(RecorderError::CounterRecordingInFlight)
    );
    assert_eq!(
        recorder.end_span(&mut encoder),
        Err(RecorderError::NoActiveCounterSpan)
    );
    recorder
        .begin_span(&mut encoder, Class::Dense)
        .expect("span");
    assert_eq!(
        recorder.begin_span(&mut encoder, Class::Copy),
        Err(RecorderError::NestedCounterSpan)
    );
    assert_eq!(
        recorder.finish_encoding(&encoder),
        Err(RecorderError::UnclosedCounterSpan)
    );
    recorder.end_span(&mut encoder).expect("end span");
    assert_eq!(
        recorder.begin_span(&mut encoder, Class::Copy),
        Err(RecorderError::CounterSpanCapacityExceeded)
    );
    recorder.finish_encoding(&encoder).expect("finish");
    assert_eq!(
        recorder.read_after_completion().map(|_| ()),
        Err(RecorderError::CounterCommandNotCompleted)
    );
    recorder.cancel_encoding(&encoder).expect("cancel");
    drop(encoder);
    drop(pass);
    let next = CommandBuffer::from_queue(&queue);
    recorder.begin_command(&next).expect("begin again");
    {
        let pass = OwnedPass::compute(next.clone());
        let encoder = pass.encoder();
        recorder.finish_encoding(&encoder).expect("finish empty");
    }
    next.commit();
    next.wait();
    assert!(next.failure().is_none(), "CounterConsumerGpuFailure");
    assert_eq!(0, recorder.read_after_completion().unwrap().len());
    for aggregate in recorder.aggregates() {
        assert_eq!(0, aggregate.calls);
    }
    recorder.discard_after_completion().expect("discard");
}

/// Upstream: `metal_counter_consumer.zig:226  test "completed recorder reuses
/// bounded samples and read results do not double count"`.
#[test]
fn completed_recorder_reuses_bounded_samples_and_read_results_do_not_double_count() {
    let Some(device) = supported_device() else {
        return;
    };
    let mut consumer = Consumer::init(&device).expect("the counter consumer compiles");
    let mut recorder = Recorder::init(
        &device,
        Options {
            enabled: true,
            max_spans: 3,
        },
    )
    .expect("the recorder");
    consumer.execute(&mut recorder).expect("execute");
    let first = recorder.read_after_completion().unwrap().to_vec();
    let prior_end = first[2].end_timestamp;
    let _ = recorder.read_after_completion().unwrap().len();
    for kind in CLASSES {
        assert_eq!(1, recorder.aggregates()[kind.index()].calls);
    }
    consumer.execute(&mut recorder).expect("execute again");
    let second = recorder.read_after_completion().unwrap().to_vec();
    assert_eq!(3, second.len());
    assert!(second[0].begin_timestamp >= prior_end);
    for kind in CLASSES {
        assert_eq!(1, recorder.aggregates()[kind.index()].calls);
    }
}
