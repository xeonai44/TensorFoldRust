//! A bounded model-free Metal capability and timestamp probe; no weights or
//! engine integration.
//!
//! Port of `zig/src/metal_counters.zig` (24 lines) over
//! `tensorfold_metal::counter_consumer`. JSON is written by hand (the crate
//! carries no JSON dependency); keys and number shapes mirror upstream's
//! `std.json.Stringify.value`.

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    use std::fmt::Write as _;

    use tensorfold_metal::counter_consumer::{Consumer, ELEMENT_COUNT};
    use tensorfold_metal::counters::{self, ClockSample, Mode};
    use tensorfold_metal::gpu_profile::Class;
    use tensorfold_metal::Gpu;

    const USAGE: &str = "Usage: tf-metal-counters [--capability | --help]\n";
    fn class_name(class: Class) -> &'static str {
        match class {
            Class::Dense => "dense",
            Class::Norm => "norm",
            Class::Xsum => "xsum",
            Class::Embedding => "embedding",
            Class::Copy => "copy",
            Class::Activation => "activation",
            Class::GdnPrepare => "gdn_prepare",
            Class::GdnScan => "gdn_scan",
            Class::GdnGate => "gdn_gate",
            Class::StatePublish => "state_publish",
            Class::AttentionPrepare => "attention_prepare",
            Class::Attention => "attention",
            Class::Drafter => "drafter",
            Class::Route => "route",
            Class::Experts => "experts",
        }
    }
    fn mode_name(mode: Mode) -> &'static str {
        match mode {
            Mode::Unsupported => "unsupported",
            Mode::Dispatch => "dispatch",
            Mode::Stage => "stage",
        }
    }
    fn capability_json(capability: &counters::Capability) -> String {
        format!(
            "{{\"timestamp_set\":{},\"timestamp_counter\":{},\"clock_calibration\":{},\"stage_boundary\":{},\"dispatch_boundary\":{}}}",
            capability.timestamp_set,
            capability.timestamp_counter,
            capability.clock_calibration,
            capability.stage_boundary,
            capability.dispatch_boundary
        )
    }
    fn clock_json(sample: ClockSample) -> String {
        format!("{{\"cpu\":{},\"gpu\":{}}}", sample.cpu, sample.gpu)
    }
    fn all_classes() -> String {
        let tags = [
            Class::Dense,
            Class::Norm,
            Class::Xsum,
            Class::Embedding,
            Class::Copy,
            Class::Activation,
            Class::GdnPrepare,
            Class::GdnScan,
            Class::GdnGate,
            Class::StatePublish,
            Class::AttentionPrepare,
            Class::Attention,
            Class::Drafter,
            Class::Route,
            Class::Experts,
        ];
        let mut out = String::from("[");
        for (i, c) in tags.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", class_name(*c));
        }
        out.push(']');
        out
    }
    fn error_json(
        capability: &counters::Capability,
        message: &str,
    ) -> String {
        format!(
            "{{\"status\":\"error\",\"error\":\"{}\",\"mode\":\"{}\",\"capability\":{}}}",
            message,
            mode_name(capability.mode()),
            capability_json(capability)
        )
    }

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        print!("{USAGE}");
        return std::process::ExitCode::SUCCESS;
    }
    let capability_only = args.len() == 1 && args[0] == "--capability";
    if !args.is_empty() && !capability_only {
        println!("{{\"status\":\"error\",\"error\":\"InvalidArguments\"}}");
        return std::process::ExitCode::from(2);
    }
    let Some(gpu) = Gpu::open() else {
        println!("{{\"status\":\"unsupported\",\"error\":\"NoDevice\"}}");
        return std::process::ExitCode::from(2);
    };
    let device = gpu.device().clone();
    let capability = counters::query(&device);
    let mode = capability.mode();
    if capability_only || mode == Mode::Unsupported {
        println!(
            "{{\"status\":\"{}\",\"mode\":\"{}\",\"capability\":{},\"stage_sampling_exercised\":false,\"dispatch_sampling_exercised\":false}}",
            if mode == Mode::Unsupported { "unsupported" } else { "capability" },
            mode_name(mode),
            capability_json(&capability)
        );
        return std::process::ExitCode::from(if capability_only { 0 } else { 2 });
    }
    let mut operators = match Consumer::init(&device) {
        Ok(c) => c,
        Err(err) => {
            println!("{}", error_json(&capability, &err.to_string()));
            return std::process::ExitCode::from(1);
        }
    };
    let report = match operators.probe() {
        Ok(r) => r,
        Err(err) => {
            println!("{}", error_json(&capability, &err.to_string()));
            return std::process::ExitCode::from(1);
        }
    };
    let calibration = report.calibration;
    let seconds_per_tick = match calibration.seconds_per_tick() {
        Ok(v) => v,
        Err(err) => {
            println!("{}", error_json(&capability, &err.to_string()));
            return std::process::ExitCode::from(1);
        }
    };
    let mut spans = String::from("[");
    for (i, span) in report.spans.iter().enumerate() {
        if i > 0 {
            spans.push(',');
        }
        let _ = write!(
            spans,
            "{{\"kind\":\"{}\",\"begin_timestamp\":{},\"end_timestamp\":{},\"gpu_seconds\":{}}}",
            class_name(span.kind),
            span.begin_timestamp,
            span.end_timestamp,
            span.gpu_seconds
        );
    }
    spans.push(']');
    let mut aggregates = String::from("[");
    for (i, aggregate) in report.aggregates.iter().enumerate() {
        if i > 0 {
            aggregates.push(',');
        }
        let _ = write!(
            aggregates,
            "{{\"calls\":{},\"gpu_seconds\":{}}}",
            aggregate.calls, aggregate.gpu_seconds
        );
    }
    aggregates.push(']');
    println!(
        "{{\"status\":\"ok\",\"mode\":\"{}\",\"capability\":{},\"stage_sampling_exercised\":{},\"dispatch_sampling_exercised\":{},\"elements\":{},\"dependent_stages\":{},\"instrumented_fp32_bit_identity\":true,\"independent_expected_fp32_bits\":true,\"in_flight_read_reset_deinit_rejected\":{},\"timing_source\":\"calibrated_gpu_counter_samples\",\"clock_calibration\":{{\"before\":{},\"after\":{}}},\"seconds_per_gpu_tick\":{},\"spans\":{},\"aggregate_classes\":{},\"aggregates\":{}}}",
        mode_name(mode),
        capability_json(&capability),
        mode == Mode::Stage,
        mode == Mode::Dispatch,
        ELEMENT_COUNT,
        report.spans.len(),
        report.in_flight_rejected,
        clock_json(calibration.before),
        clock_json(calibration.after),
        seconds_per_tick,
        spans,
        all_classes(),
        aggregates
    );
    std::process::ExitCode::SUCCESS
}
